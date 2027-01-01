const std = @import("std");
const hal = @import("hal.zig");

pub const RawAqlPacket = [64]u8;

pub const PatchKind = enum(u8) {
    pos_u32,
    tok_len_u32,
    seq_len_u32,
    last_pos_u32,
    rand_f32,
    ple_e_va_u64,
    base_bank_u32,
    rope_delta_i32,
    tok_u32,
    temp_f32,
    top_p_f32,
    top_k_u32,
    y_va_u64,
    uv_va_u64,
    glp_alphas_va_u64,
    glp_masks_va_u64,
    spec_anchor_tok_u32,
    spec_seed_u64,
    spec_block_mask_va_u64,
    spec_active_k_u32,
    spec_bank_idx_u32,
    pp_seq_u32,
    pp_slot_u32,
    pp_stage_va_u64,
    pp_flag_va_u64,
};

pub const PatchContext = struct {
    pos_per_seq: []const u32 = &.{},
    tok_len_per_seq: ?[]const u32 = null,
    rand_per_seq: []const f32 = &.{},
    rope_delta_per_seq: ?[]const i32 = null,
    tok_per_seq: ?[]const u32 = null,
    temp_per_seq: ?[]const f32 = null,
    top_p_per_seq: ?[]const f32 = null,
    top_k_per_seq: ?[]const u32 = null,
    ple_base_va: u64 = 0,
    ple_stride_bytes: u64 = 0,
    base_bank: u32 = 0,
    glp_alphas_va: u64 = 0,
    glp_masks_va: u64 = 0,
    spec_anchor_tok_per_seq: ?[]const u32 = null,
    spec_seed_per_seq: ?[]const u64 = null,
    spec_block_mask_va: ?u64 = null,
    spec_active_k_per_seq: ?[]const u32 = null,
    spec_bank_idx_per_seq: ?[]const u32 = null,
    pp_seq: u32 = 0,
    pp_slot: u32 = 0,
    pp_in_stage_va: u64 = 0,
    pp_in_flag_va: u64 = 0,
    pp_out_stage_va: u64 = 0,
    pp_out_flag_va: u64 = 0,
};

pub const VisionPlaneVas = struct {
    y_va: u64,
    uv_va: u64,
};

pub const DecodeDispatchMode = enum {
    persistent_megakernel,
    aql_graph_replay,
    eager_allowed,
};

pub const GraphCaptureMode = enum {
    strict_zero_eager,
    allow_eager_fallback,
};

/// Compile-time zero-eager decode proof token for `serve`:
/// only `.persistent_megakernel` and `.aql_graph_replay` exist; there is no
/// eager per-kernel decode variant in this union.
pub const ServeDecodePath = union(enum) {
    persistent_megakernel: struct {
        worker_id: u32 = 0,
        max_batch: u32 = 1,
    },
    aql_graph_replay: struct {
        graph: *const AqlGraph,
        captured_new: bool = false,
    },

    pub fn isZeroEager(self: ServeDecodePath) bool {
        return switch (self) {
            .persistent_megakernel, .aql_graph_replay => true,
        };
    }

    pub fn dispatchMode(self: ServeDecodePath) DecodeDispatchMode {
        return switch (self) {
            .persistent_megakernel => .persistent_megakernel,
            .aql_graph_replay => .aql_graph_replay,
        };
    }
};

/// Structural capture-or-replay gate for decode and vision AQL graphs.
/// In `.strict_zero_eager` mode, any attempt to proceed without either an
/// active persistent megakernel or an AQL graph capture/replay fails closed
/// with `error.EagerDecodeForbidden`.
pub const GraphCaptureSink = struct {
    mode: GraphCaptureMode = .strict_zero_eager,
    can_use_graph: bool = false,
    capturing: bool = false,
    replayed: bool = false,
    used_megakernel: bool = false,
    graph: ?*const AqlGraph = null,

    pub fn init(mode: GraphCaptureMode, can_use_graph: bool) hal.Error!GraphCaptureSink {
        if (mode == .strict_zero_eager and !can_use_graph) {
            return error.EagerDecodeForbidden;
        }
        return .{
            .mode = mode,
            .can_use_graph = can_use_graph,
        };
    }

    pub fn forMegakernel(mode: GraphCaptureMode) GraphCaptureSink {
        return .{
            .mode = mode,
            .can_use_graph = false,
            .used_megakernel = true,
        };
    }

    pub fn markCaptureStart(self: *GraphCaptureSink, g: *const AqlGraph) void {
        self.capturing = true;
        self.graph = g;
    }

    pub fn validateBeforeReplay(self: *const GraphCaptureSink, g: *const AqlGraph) hal.Error!void {
        if (self.mode == .strict_zero_eager and !g.hasRecordedOps()) {
            return error.EagerDecodeForbidden;
        }
    }

    pub fn markReplayed(self: *GraphCaptureSink, g: *const AqlGraph, captured_new: bool) hal.Error!ServeDecodePath {
        try self.validateBeforeReplay(g);
        self.capturing = false;
        self.replayed = true;
        self.graph = g;
        return .{ .aql_graph_replay = .{
            .graph = g,
            .captured_new = captured_new,
        } };
    }

    pub fn resolveServeDecodePath(self: *const GraphCaptureSink, worker_id: u32, max_batch: u32) hal.Error!ServeDecodePath {
        if (self.used_megakernel) {
            return .{ .persistent_megakernel = .{
                .worker_id = worker_id,
                .max_batch = max_batch,
            } };
        }
        if (self.replayed) {
            if (self.graph) |g| {
                return .{ .aql_graph_replay = .{
                    .graph = g,
                    .captured_new = false,
                } };
            }
        }
        return error.EagerDecodeForbidden;
    }
};

pub const PatchSlot = struct {
    kernarg_off: u32,
    seq_idx: u16,
    kind: PatchKind,
};

pub const BankVaPatch = struct {
    kernarg_off: u32,
    count: u8,
    num_banks: u8,
    vas: [8]u64,
};

pub const FallbackOp = union(enum) {
    kernel: struct {
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        ka_off: u32,
        ka_len: u32,
        opts: hal.DispatchOpts,
    },
    barrier: struct {
        dep_count: u8,
        deps: [5]hal.Signal,
    },
    copy: struct {
        dst_va: u64,
        src_va: u64,
        nbytes: usize,
    },
};

/// Reusable native KFD AQL command graph: records raw 64-byte AQL packets
/// and pinned host kernarg slices once, then replays them in a single queue
/// write + single doorbell ring (`O(1)` host dispatch overhead).
pub const AqlGraph = struct {
    pub const PhaseMark = struct {
        pkt_idx: u32,
        phase_id: u8,
    };

    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    kernarg_buf: hal.GpuBuf,
    kernarg_pos: usize = 0,
    kernarg_cap: usize,
    packets: std.ArrayList(RawAqlPacket) = .empty,
    patches: std.ArrayList(PatchSlot) = .empty,
    bank_va_patches: std.ArrayList(BankVaPatch) = .empty,
    fallback_ops: std.ArrayList(FallbackOp) = .empty,
    uses_fallback_replay: bool = false,
    phase_marks: std.ArrayList(PhaseMark) = .empty,
    internal_signals: std.ArrayList(hal.Signal) = .empty,
    last_is_barrier_safe: bool = true,
    has_link_gate: bool = false,
    last_ka_off: u32 = 0,
    // Barrier-free low-M kernel chaining state (HIX2_AQL_CHAIN=1).
    chain_enabled: bool = false,
    chain_ctr_dirty: bool = false,
    chain_gpu: ?hal.GpuInfo = null,
    chain_ctr_buf: ?hal.GpuBuf = null,
    chain_has_open_window: bool = false,
    chain_window_load_bp: u32 = 0,
    chain_window_has_wait: bool = false,
    chain_window_wait_target: u64 = 0,
    chain_done_ctas: u64 = 0,
    chain_pending_done: std.ArrayList(PendingDonePatch) = .empty,
    chain_target_patches: std.ArrayList(ChainTargetPatch) = .empty,
    chain_replays: u64 = 0,
    chain_stages_chained: u32 = 0,
    chain_stages_barrier: u32 = 0,

    pub const PendingDonePatch = struct {
        flags_ka_off: u32,
        ctas: u32,
    };

    pub const ChainTargetPatch = struct {
        wait_target_ka_off: u32,
        rel_wait_target: u64,
    };

    pub const ChainStageSelection = struct {
        use_chain: bool = false,
        kernel: hal.KernelDesc,
        ticket_rel_off: u32 = 0,
        grid_ctas: u32 = 0,
        stage_bp: u32 = 0,
    };

    pub const ChainDispatchPlan = struct {
        use_chain: bool = false,
        emit_aql_barrier: bool = true,
        ticket: hal.AqlChainTicket = .{},
    };

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        ka_capacity: usize,
    ) hal.Error!AqlGraph {
        const cap = std.mem.alignForward(usize, @max(ka_capacity, 4096), 4096);
        const ka_buf = try device.allocMem(dev_idx, cap, .host_pinned);
        return .{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .kernarg_buf = ka_buf,
            .kernarg_cap = @intCast(ka_buf.size),
            .uses_fallback_replay = (device.gfxTarget(dev_idx) == hal.METAL_GFX_TARGET),
        };
    }

    pub fn hasRecordedOps(self: *const AqlGraph) bool {
        return self.packets.items.len > 0 or (self.uses_fallback_replay and self.fallback_ops.items.len > 0);
    }

    pub fn deinit(self: *AqlGraph) void {
        self.packets.deinit(self.allocator);
        self.patches.deinit(self.allocator);
        self.bank_va_patches.deinit(self.allocator);
        self.fallback_ops.deinit(self.allocator);
        self.phase_marks.deinit(self.allocator);
        self.internal_signals.deinit(self.allocator);
        self.chain_pending_done.deinit(self.allocator);
        self.chain_target_patches.deinit(self.allocator);
        if (self.chain_ctr_buf) |buf| self.device.freeMem(buf);
        self.device.freeMem(self.kernarg_buf);
    }

    pub fn reset(self: *AqlGraph) void {
        if (self.chain_ctr_buf) |buf| {
            if (self.chain_ctr_dirty or self.chain_replays > 0 or self.chain_done_ctas > 0) {
                const zeros: [8]u8 = @splat(0);
                if (self.device.copyH2D(buf, 0, &zeros)) |_| {
                    self.chain_ctr_dirty = false;
                } else |_| {
                    self.chain_ctr_dirty = true;
                }
            }
        }
        self.kernarg_pos = 0;
        self.packets.clearRetainingCapacity();
        self.patches.clearRetainingCapacity();
        self.bank_va_patches.clearRetainingCapacity();
        self.fallback_ops.clearRetainingCapacity();
        self.phase_marks.clearRetainingCapacity();
        self.internal_signals.clearRetainingCapacity();
        self.last_is_barrier_safe = true;
        self.has_link_gate = false;
        self.last_ka_off = 0;
        self.chain_enabled = false;
        self.chain_has_open_window = false;
        self.chain_window_load_bp = 0;
        self.chain_window_has_wait = false;
        self.chain_window_wait_target = 0;
        self.chain_done_ctas = 0;
        self.chain_pending_done.clearRetainingCapacity();
        self.chain_target_patches.clearRetainingCapacity();
        self.chain_replays = 0;
        self.chain_stages_chained = 0;
        self.chain_stages_barrier = 0;
    }

    /// Records an internal cross-queue completion signal owned by this graph so
    /// callers can re-arm all peer signals to `1` before ringing any doorbell.
    pub fn recordInternalSignal(self: *AqlGraph, sig: hal.Signal) hal.Error!void {
        if (sig.handle_va == 0) return;
        for (self.internal_signals.items) |existing| {
            if (existing.handle_va == sig.handle_va) return;
        }
        try self.internal_signals.append(self.allocator, sig);
    }

    /// Re-arms every internal cross-queue signal owned by this graph to `1`
    /// with release semantics before replaying the graph.
    pub fn resetInternalSignals(self: *const AqlGraph) void {
        for (self.internal_signals.items) |sig| {
            if (sig.host_ptr) |hp| {
                @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(hp))), 1, .release);
            }
        }
    }

    /// Re-arms every internal cross-queue signal across a set of paired graphs
    /// before ANY peer queue rings its doorbell, preventing waiter/signaler races.
    pub fn resetInternalSignalsMany(graphs: []const *const AqlGraph) void {
        for (graphs) |g| g.resetInternalSignals();
    }

    pub fn markPhase(self: *AqlGraph, phase_id: u8) hal.Error!void {
        if (self.packets.items.len == 0) return;
        const pkt_idx: u32 = @intCast(self.packets.items.len - 1);
        if (self.phase_marks.items.len > 0) {
            const last = &self.phase_marks.items[self.phase_marks.items.len - 1];
            if (last.pkt_idx == pkt_idx) {
                last.phase_id = phase_id;
                return;
            }
        }
        try self.phase_marks.append(self.allocator, .{
            .pkt_idx = pkt_idx,
            .phase_id = phase_id,
        });
    }

    pub fn vramBytes(self: *const AqlGraph) u64 {
        const ctr_sz: u64 = if (self.chain_ctr_buf) |b| b.size else 0;
        return self.kernarg_buf.size + ctr_sz;
    }

    /// Enables barrier-free low-M kernel chaining on this graph capture and
    /// lazily allocates + zeroes the 8-byte monotonic GPU arrival counter.
    pub fn enableChain(self: *AqlGraph, gpu: hal.GpuInfo) hal.Error!void {
        self.chain_gpu = gpu;
        if (self.chain_ctr_buf == null) {
            const buf = try self.device.allocMem(self.dev_idx, 64, .device_cached);
            errdefer self.device.freeMem(buf);
            const zeros: [8]u8 = @splat(0);
            try self.device.copyH2D(buf, 0, &zeros);
            self.chain_ctr_buf = buf;
            self.chain_ctr_dirty = false;
        } else if (self.chain_ctr_dirty) {
            const zeros: [8]u8 = @splat(0);
            try self.device.copyH2D(self.chain_ctr_buf.?, 0, &zeros);
            self.chain_ctr_dirty = false;
        }
        self.chain_enabled = true;
    }

    /// Evaluates whether a captured dispatch can safely use its `<kernel>_chain`
    /// wrapper under the M <= 64 and `grid_ctas <= resident_ctas_cap` guards.
    pub fn selectChainStage(
        self: *const AqlGraph,
        base_k: hal.KernelDesc,
        chain_opt: ?hal.AqlChainDispatch,
        args_len: usize,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
    ) ChainStageSelection {
        if (!self.chain_enabled) return .{ .kernel = base_k };
        const ctr_buf = self.chain_ctr_buf orelse return .{ .kernel = base_k };
        if (ctr_buf.va == 0) return .{ .kernel = base_k };
        const gpu = self.chain_gpu orelse return .{ .kernel = base_k };
        const ch = chain_opt orelse return .{ .kernel = base_k };
        if (ch.m_tokens == 0 or ch.m_tokens > hal.MAX_AQL_CHAIN_M) {
            return .{ .kernel = base_k };
        }
        const chain_k = ch.chain_kernel orelse return .{ .kernel = base_k };
        const grid_ctas_u64 = @as(u64, grid[0]) * grid[1] * grid[2];
        const block_threads_u64 = @as(u64, block[0]) * block[1] * block[2];
        if (grid_ctas_u64 == 0 or grid_ctas_u64 > std.math.maxInt(u32) or
            block_threads_u64 == 0 or block_threads_u64 > std.math.maxInt(u32))
        {
            return .{ .kernel = base_k };
        }
        const ticket_off = std.mem.alignForward(usize, args_len, @alignOf(hal.AqlChainTicket));
        const ticket_end = ticket_off + @sizeOf(hal.AqlChainTicket);
        if (ticket_end > chain_k.kernarg_size) {
            return .{ .kernel = base_k };
        }
        if (chain_k.hidden_offset) |hid| {
            if (ticket_end > hid) return .{ .kernel = base_k };
        }
        const grid_ctas: u32 = @intCast(grid_ctas_u64);
        const total_lds = chain_k.group_segment_size + lds_bytes;
        const cap_ctas = hal.maxResidentCtasForKernel(
            gpu,
            @intCast(block_threads_u64),
            total_lds,
            chain_k,
        );
        if (cap_ctas == 0 or grid_ctas > cap_ctas) {
            return .{ .kernel = base_k };
        }
        const stage_bp: u32 = @intCast(((@as(u64, grid_ctas) * 10_000) + cap_ctas - 1) / cap_ctas);
        return .{
            .use_chain = true,
            .kernel = chain_k,
            .ticket_rel_off = @intCast(ticket_off),
            .grid_ctas = grid_ctas,
            .stage_bp = stage_bp,
        };
    }

    /// Closes any open chain window cleanly when an unchained dispatch runs,
    /// returning the effective AQL packet `barrier` bit.
    pub fn onUnchainedDispatch(self: *AqlGraph, opts_barrier: bool) bool {
        const had_open = self.chain_has_open_window;
        self.chain_has_open_window = false;
        self.chain_window_load_bp = 0;
        self.chain_window_has_wait = false;
        self.chain_window_wait_target = self.chain_done_ctas;
        self.chain_pending_done.clearRetainingCapacity();
        if (self.chain_enabled) {
            self.chain_stages_barrier += 1;
        }
        return opts_barrier or had_open;
    }

    /// Plans & records chaining state for a `ChainStageSelection` once `ka_off`
    /// has been allocated, patching prior `pending_done` stages with `FLAG_DONE`
    /// when chaining into an open window.
    pub fn recordChainDispatch(
        self: *AqlGraph,
        sel: ChainStageSelection,
        opts_barrier: bool,
        ka_off: u32,
    ) hal.Error!ChainDispatchPlan {
        if (!sel.use_chain) {
            return .{
                .use_chain = false,
                .emit_aql_barrier = self.onUnchainedDispatch(opts_barrier),
                .ticket = .{},
            };
        }
        const ctr_va = (self.chain_ctr_buf orelse return error.InvalidGpu).va;
        const hp = self.kernarg_buf.host_ptr orelse return error.OutOfMemory;
        const ticket_ka_off: u32 = ka_off + sel.ticket_rel_off;
        const flags_ka_off: u32 = ticket_ka_off + @offsetOf(hal.AqlChainTicket, "flags");
        const wait_ka_off: u32 = ticket_ka_off + @offsetOf(hal.AqlChainTicket, "wait_target");

        const fits_window = self.chain_has_open_window and
            (self.chain_window_load_bp + sel.stage_bp <= 10_000);

        if (fits_window and opts_barrier) {
            for (self.chain_pending_done.items) |pd| {
                const cur_flags = std.mem.readInt(u32, hp[pd.flags_ka_off..][0..4], .little);
                std.mem.writeInt(u32, hp[pd.flags_ka_off..][0..4], cur_flags | hal.AQL_CHAIN_FLAG_DONE, .little);
                self.chain_done_ctas += pd.ctas;
            }
            self.chain_pending_done.clearRetainingCapacity();
            self.chain_window_wait_target = self.chain_done_ctas;
            self.chain_window_has_wait = true;
            self.chain_window_load_bp += sel.stage_bp;

            try self.chain_target_patches.append(self.allocator, .{
                .wait_target_ka_off = wait_ka_off,
                .rel_wait_target = self.chain_window_wait_target,
            });
            try self.chain_pending_done.append(self.allocator, .{
                .flags_ka_off = flags_ka_off,
                .ctas = sel.grid_ctas,
            });
            self.chain_stages_chained += 1;
            return .{
                .use_chain = true,
                .emit_aql_barrier = false,
                .ticket = .{
                    .counter_va = ctr_va,
                    .wait_target = self.chain_window_wait_target,
                    .flags = hal.AQL_CHAIN_FLAG_WAIT,
                    .pad = 0,
                },
            };
        }

        if (fits_window and !opts_barrier) {
            self.chain_window_load_bp += sel.stage_bp;
            if (self.chain_window_has_wait) {
                try self.chain_target_patches.append(self.allocator, .{
                    .wait_target_ka_off = wait_ka_off,
                    .rel_wait_target = self.chain_window_wait_target,
                });
            }
            try self.chain_pending_done.append(self.allocator, .{
                .flags_ka_off = flags_ka_off,
                .ctas = sel.grid_ctas,
            });
            self.chain_stages_chained += 1;
            return .{
                .use_chain = true,
                .emit_aql_barrier = false,
                .ticket = .{
                    .counter_va = ctr_va,
                    .wait_target = if (self.chain_window_has_wait) self.chain_window_wait_target else 0,
                    .flags = if (self.chain_window_has_wait) hal.AQL_CHAIN_FLAG_WAIT else hal.AQL_CHAIN_FLAG_NONE,
                    .pad = 0,
                },
            };
        }

        // Either opening the first window or splitting cleanly after a full window.
        self.chain_pending_done.clearRetainingCapacity();
        self.chain_has_open_window = true;
        self.chain_window_load_bp = sel.stage_bp;
        self.chain_window_has_wait = false;
        self.chain_window_wait_target = self.chain_done_ctas;
        try self.chain_pending_done.append(self.allocator, .{
            .flags_ka_off = flags_ka_off,
            .ctas = sel.grid_ctas,
        });
        self.chain_stages_barrier += 1;
        return .{
            .use_chain = true,
            .emit_aql_barrier = true,
            .ticket = .{
                .counter_va = ctr_va,
                .wait_target = 0,
                .flags = hal.AQL_CHAIN_FLAG_NONE,
                .pad = 0,
            },
        };
    }

    /// Patches monotonic replay epoch wait targets into all chained kernargs
    /// before replaying this graph, avoiding per-replay VRAM counter resets.
    pub fn prepareChainReplay(self: *AqlGraph) void {
        if (!self.chain_enabled) return;
        const hp = self.kernarg_buf.host_ptr orelse return;
        const epoch_base = self.chain_replays * self.chain_done_ctas;
        for (self.chain_target_patches.items) |p| {
            std.mem.writeInt(u64, hp[p.wait_target_ka_off..][0..8], epoch_base + p.rel_wait_target, .little);
        }
        self.chain_replays += 1;
    }

    pub fn allocKernarg(self: *AqlGraph, size: usize) hal.Error!usize {
        const aligned_sz = std.mem.alignForward(usize, size, 64);
        const needed = std.math.add(usize, self.kernarg_pos, aligned_sz) catch return error.OutOfMemory;
        if (needed > self.kernarg_cap) {
            try self.growKernarg(needed);
        }
        const off = self.kernarg_pos;
        self.kernarg_pos = needed;
        return off;
    }

    /// Dynamically doubles (or grows to `needed`, page-aligned) the host-pinned
    /// kernarg arena and rebases every recorded AQL kernel dispatch packet's
    /// `kernarg_address` (`bytes 40..48`). Barrier packets (`type != 2`) and
    /// offset-based patch tables remain untouched.
    fn growKernarg(self: *AqlGraph, needed: usize) hal.Error!void {
        const max_cap: usize = (@as(usize, std.math.maxInt(u32)) + 1) & ~@as(usize, 4095);
        if (needed > max_cap) {
            std.debug.print("[aql-graph] kernarg exceeds u32 offset limit dev={d} pos={d} need={d} cap={d} pkts={d}\n", .{
                self.dev_idx,
                self.kernarg_pos,
                needed - self.kernarg_pos,
                self.kernarg_cap,
                self.packets.items.len,
            });
            return error.OutOfMemory;
        }
        const doubled = std.math.mul(usize, self.kernarg_cap, 2) catch max_cap;
        const new_cap = @min(max_cap, std.mem.alignForward(usize, @max(doubled, needed), 4096));
        const new_buf = self.device.allocMem(self.dev_idx, new_cap, .host_pinned) catch |err| {
            std.debug.print("[aql-graph] kernarg grow allocMem failed dev={d} old_cap={d} new_cap={d} pkts={d}: {s}\n", .{
                self.dev_idx,
                self.kernarg_cap,
                new_cap,
                self.packets.items.len,
                @errorName(err),
            });
            return err;
        };
        const new_hp = new_buf.host_ptr orelse {
            self.device.freeMem(new_buf);
            return error.OutOfMemory;
        };
        const old_buf = self.kernarg_buf;
        if (self.kernarg_pos > 0) {
            const old_hp = old_buf.host_ptr orelse {
                self.device.freeMem(new_buf);
                return error.OutOfMemory;
            };
            @memcpy(new_hp[0..self.kernarg_pos], old_hp[0..self.kernarg_pos]);
        }
        const old_end = old_buf.va +| old_buf.size;
        for (self.packets.items) |*pkt| {
            if ((pkt[0] & 0xFF) != 2) continue; // HSA_PACKET_TYPE_KERNEL_DISPATCH
            const ka_va = std.mem.readInt(u64, pkt[40..48], .little);
            if (ka_va >= old_buf.va and ka_va < old_end) {
                std.mem.writeInt(u64, pkt[40..48], new_buf.va + (ka_va - old_buf.va), .little);
            }
        }
        self.device.freeMem(old_buf);
        self.kernarg_buf = new_buf;
        self.kernarg_cap = @intCast(new_buf.size);
    }

    pub fn recordPatch(self: *AqlGraph, seq_idx: u16, field_byte_offset: usize, kind: PatchKind) hal.Error!void {
        const off = @as(usize, self.last_ka_off) + field_byte_offset;
        const sz: usize = switch (kind) {
            .ple_e_va_u64, .y_va_u64, .uv_va_u64, .glp_alphas_va_u64, .glp_masks_va_u64, .spec_seed_u64, .spec_block_mask_va_u64 => 8,
            else => 4,
        };
        if (off + sz > self.kernarg_cap) return error.OutOfMemory;
        self.patches.append(self.allocator, .{
            .kernarg_off = @intCast(off),
            .seq_idx = seq_idx,
            .kind = kind,
        }) catch return error.OutOfMemory;
    }

    pub fn recordBankVaPatch(
        self: *AqlGraph,
        field_byte_offset: usize,
        count: u8,
        num_banks: u8,
        vas: [8]u64,
    ) hal.Error!void {
        const off = @as(usize, self.last_ka_off) + field_byte_offset;
        if (off + @as(usize, count) * 8 > self.kernarg_cap) return error.OutOfMemory;
        self.bank_va_patches.append(self.allocator, .{
            .kernarg_off = @intCast(off),
            .count = count,
            .num_banks = num_banks,
            .vas = vas,
        }) catch return error.OutOfMemory;
    }

    pub fn applyPatchContext(self: *const AqlGraph, ctx: PatchContext) void {
        const hp = self.kernarg_buf.host_ptr orelse return;
        applyPatchesToSliceWithContext(hp, self.patches.items, self.bank_va_patches.items, ctx);
    }

    pub fn applyPatches(self: *const AqlGraph, pos_per_seq: []const u32, rand_per_seq: []const f32) void {
        self.applyPatchContext(.{
            .pos_per_seq = pos_per_seq,
            .rand_per_seq = rand_per_seq,
        });
    }

    pub fn applyPatchesEx(
        self: *const AqlGraph,
        pos_per_seq: []const u32,
        rand_per_seq: []const f32,
        ple_base_va: u64,
        ple_stride_bytes: u64,
    ) void {
        self.applyPatchContext(.{
            .pos_per_seq = pos_per_seq,
            .rand_per_seq = rand_per_seq,
            .ple_base_va = ple_base_va,
            .ple_stride_bytes = ple_stride_bytes,
        });
    }

    pub fn applyPatchesExWithLen(
        self: *const AqlGraph,
        pos_per_seq: []const u32,
        tok_len_per_seq: ?[]const u32,
        rand_per_seq: []const f32,
        ple_base_va: u64,
        ple_stride_bytes: u64,
    ) void {
        self.applyPatchContext(.{
            .pos_per_seq = pos_per_seq,
            .tok_len_per_seq = tok_len_per_seq,
            .rand_per_seq = rand_per_seq,
            .ple_base_va = ple_base_va,
            .ple_stride_bytes = ple_stride_bytes,
        });
    }

    pub fn applyPatchesExWithLenAndBank(
        self: *const AqlGraph,
        pos_per_seq: []const u32,
        tok_len_per_seq: ?[]const u32,
        rand_per_seq: []const f32,
        ple_base_va: u64,
        ple_stride_bytes: u64,
        base_bank: u32,
    ) void {
        self.applyPatchContext(.{
            .pos_per_seq = pos_per_seq,
            .tok_len_per_seq = tok_len_per_seq,
            .rand_per_seq = rand_per_seq,
            .ple_base_va = ple_base_va,
            .ple_stride_bytes = ple_stride_bytes,
            .base_bank = base_bank,
        });
    }

    pub fn applyVisionPatches(self: *const AqlGraph, planes: []const VisionPlaneVas) void {
        const hp = self.kernarg_buf.host_ptr orelse return;
        applyVisionPatchesToSlice(hp, self.patches.items, planes);
    }

    /// Returns the GPU virtual address of the first recorded kernarg patch slot
    /// matching `(seq_idx, kind)`, or `null` if not present or the kernarg buffer
    /// has no GPU mapping. Used to bind `MpkStepState.patch_*_va` directly to
    /// in-graph kernargs for zero-host-sync device-side patching.
    pub fn patchSlotVa(self: *const AqlGraph, seq_idx: u16, kind: PatchKind) ?u64 {
        if (self.kernarg_buf.va == 0) return null;
        for (self.patches.items) |slot| {
            if (slot.seq_idx == seq_idx and slot.kind == kind) {
                return self.kernarg_buf.va + slot.kernarg_off;
            }
        }
        return null;
    }

    /// Records the 1-wave Wave32 MPK step-scheduler epilogue kernel into this
    /// graph capture when strictly 100% resident (`cu_mask_full_residency`).
    /// Returns `false` (and emits no packet) when CU-mask residency is restricted
    /// or `state_va == 0`, so the caller cleanly falls back to host patching.
    pub fn recordMpkStepEpilogue(
        self: *AqlGraph,
        q: hal.QueueHandle,
        epilogue_k: hal.KernelDesc,
        state_va: u64,
        cu_mask_full_residency: bool,
    ) hal.Error!bool {
        if (!cu_mask_full_residency or state_va == 0) return false;
        const args: MpkStepEpilogueArgs = .{ .state_va = state_va };
        try self.device.submitKernelEx(
            q,
            epilogue_k,
            .{ 1, 1, 1 },
            .{ 32, 1, 1 },
            0,
            std.mem.asBytes(&args),
            null,
            .{ .barrier = true, .release = .system },
        );
        return true;
    }
};

// ---------------------------------------------------------------------------
// Wave C2 (K3 P1): MPK-style 1-wave device-side step-scheduler epilogue ABI
// Mirrors abi/common/hix2_common_abi.h (Hix2MpkStepState / Args).
// ---------------------------------------------------------------------------

pub const MPK_NO_STOP_TOKEN: u32 = 0xFFFF_FFFF;
pub const MPK_STEP_FLAG_NONE: u32 = 0;
pub const MPK_STEP_FLAG_PATCH_KERNARGS: u32 = 1 << 0;
pub const MPK_STEP_FLAG_SET_ACTIVE_K: u32 = 1 << 1;

pub const MpkStepStatus = enum(u32) {
    ok = 0,
    bypassed_cu_mask = 1,
    done_eos = 2,
    done_max_len = 3,
    done_already = 4,
    overflow = 5,
};

pub const MpkStepState = extern struct {
    // Cacheline 0 (bytes 0..63): mutable step state, bounds, and patch targets.
    pos: u32 = 0,
    seq_len: u32 = 0,
    active_k: u32 = 0,
    max_k: u32 = 0,
    max_seq_len: u32 = 0,
    stop_token: u32 = MPK_NO_STOP_TOKEN,
    last_token: u32 = 0,
    accepted_tokens: u32 = 1,
    target_active_k: u32 = 0,
    cu_mask_full_residency: u32 = 0,
    flags: u32 = MPK_STEP_FLAG_NONE,
    reserved0: u32 = 0,
    patch_pos_va: u64 = 0,
    patch_seq_len_va: u64 = 0,

    // Cacheline 1 (bytes 64..127): host-polled completion & termination.
    complete_seq: u64 = 0,
    done_flag: u32 = 0,
    status: u32 = @backingInt(MpkStepStatus.ok),
    patch_active_k_va: u64 = 0,
    reserved1: [10]u32 = @splat(0),
};

pub const MpkStepEpilogueArgs = extern struct {
    state_va: u64 = 0,
};

comptime {
    if (@sizeOf(MpkStepState) != 128) @compileError("MpkStepState must be 128 bytes");
    if (@alignOf(MpkStepState) != 8) @compileError("MpkStepState must be 8-byte aligned");
    if (@offsetOf(MpkStepState, "cu_mask_full_residency") != 36) @compileError("MpkStepState.cu_mask_full_residency offset mismatch");
    if (@offsetOf(MpkStepState, "patch_pos_va") != 48) @compileError("MpkStepState.patch_pos_va offset mismatch");
    if (@offsetOf(MpkStepState, "patch_seq_len_va") != 56) @compileError("MpkStepState.patch_seq_len_va offset mismatch");
    if (@offsetOf(MpkStepState, "complete_seq") != 64) @compileError("MpkStepState.complete_seq cacheline split mismatch");
    if (@offsetOf(MpkStepState, "done_flag") != 72) @compileError("MpkStepState.done_flag offset mismatch");
    if (@offsetOf(MpkStepState, "status") != 76) @compileError("MpkStepState.status offset mismatch");
    if (@offsetOf(MpkStepState, "patch_active_k_va") != 80) @compileError("MpkStepState.patch_active_k_va offset mismatch");
    if (@sizeOf(MpkStepEpilogueArgs) != 8) @compileError("MpkStepEpilogueArgs must be 8 bytes");
    if (@alignOf(MpkStepEpilogueArgs) != 8) @compileError("MpkStepEpilogueArgs must be 8-byte aligned");
}

/// Strict residency gate for engaging the MPK device-side step epilogue.
/// Disallows engagement whenever `SET_CU_MASK` restricts active CUs or the
/// persistent CTA grid would oversubscribe the resident hardware slots.
pub fn canUseMpkStepEpilogue(
    cu_mask_full_residency: bool,
    active_cus: u32,
    full_cus: u32,
    max_resident_ctas: u32,
    requested_ctas: u32,
) bool {
    return cu_mask_full_residency and
        full_cus > 0 and
        active_cus >= full_cus and
        requested_ctas > 0 and
        requested_ctas <= max_resident_ctas;
}

/// Exact CPU reference simulator mirroring `hix2_kir_mpk_epilogue.h::mpk_step_epilogue_impl`.
/// Allows deterministic host verification of state transitions, clamping, stop-token
/// / max-length termination, CU-mask bypass, kernarg patching, and wrap-free
/// `complete_seq` monotonicity without requiring live GPU hardware.
pub fn simulateMpkStepEpilogue(
    state: *MpkStepState,
    patch_pos: ?*u32,
    patch_seq_len: ?*u32,
    patch_active_k: ?*u32,
) MpkStepStatus {
    if (state.cu_mask_full_residency == 0) {
        state.status = @backingInt(MpkStepStatus.bypassed_cu_mask);
        return .bypassed_cu_mask;
    }
    if (state.done_flag != 0) {
        state.status = @backingInt(MpkStepStatus.done_already);
        return .done_already;
    }
    if (state.complete_seq == std.math.maxInt(u64)) {
        state.status = @backingInt(MpkStepStatus.overflow);
        return .overflow;
    }

    const step_tokens: u32 = if (state.accepted_tokens == 0) 1 else state.accepted_tokens;
    var next_pos: u32 = state.pos +| step_tokens;
    if (state.max_seq_len > 0 and next_pos > state.max_seq_len) {
        next_pos = state.max_seq_len;
    }

    const hit_eos = (state.stop_token != MPK_NO_STOP_TOKEN) and (state.last_token == state.stop_token);
    const hit_max_len = (state.max_seq_len > 0) and (next_pos >= state.max_seq_len);
    const is_done = hit_eos or hit_max_len;

    var next_active_k: u32 = 0;
    var next_seq_len: u32 = next_pos;
    if (!is_done) {
        var raw_k: u32 = state.active_k;
        if ((state.flags & MPK_STEP_FLAG_SET_ACTIVE_K) != 0 or state.target_active_k != 0) {
            raw_k = state.target_active_k;
        }
        if (raw_k > state.max_k) {
            raw_k = state.max_k;
        }
        if (state.max_seq_len > 0) {
            const remaining = state.max_seq_len - next_pos;
            const max_k_by_ctx = remaining - 1;
            if (raw_k > max_k_by_ctx) {
                raw_k = max_k_by_ctx;
            }
        }
        next_active_k = raw_k;
        next_seq_len = (next_pos +| 1) +| next_active_k;
        if (state.max_seq_len > 0 and next_seq_len > state.max_seq_len) {
            next_seq_len = state.max_seq_len;
        }
    }

    const status: MpkStepStatus = if (hit_eos)
        .done_eos
    else if (hit_max_len)
        .done_max_len
    else
        .ok;

    state.pos = next_pos;
    state.seq_len = next_seq_len;
    state.active_k = next_active_k;
    state.status = @backingInt(status);

    if ((state.flags & MPK_STEP_FLAG_PATCH_KERNARGS) != 0) {
        if (patch_pos) |p| p.* = next_pos;
        if (patch_seq_len) |p| p.* = next_seq_len;
        if (patch_active_k) |p| p.* = next_active_k;
    }

    if (is_done) {
        state.done_flag = 1;
    }
    state.complete_seq += 1;
    return status;
}

/// Fixed-capacity LRU cache of `AqlGraph` instances keyed by `Key`.
/// Reuses `graph.reset()` on invalidation and LRU eviction to avoid KFD GTT BO
/// destroy/remap ioctls on steady-state shape changes.
pub fn AqlGraphCache(comptime Key: type, comptime cap: usize, comptime ka_cap: usize) type {
    return struct {
        const Self = @This();

        pub const Entry = struct {
            valid: bool = false,
            initialized: bool = false,
            key: Key = undefined,
            last_used: u64 = 0,
            graph: AqlGraph = undefined,
        };

        entries: [cap]Entry = @splat(.{}),
        clock: u64 = 0,

        pub fn deinit(self: *Self) void {
            for (&self.entries) |*e| {
                if (e.initialized) {
                    e.graph.deinit();
                    e.initialized = false;
                }
                e.valid = false;
            }
        }

        pub fn invalidate(self: *Self, target: *const Entry) void {
            for (&self.entries) |*e| {
                if (@intFromPtr(e) == @intFromPtr(target)) {
                    if (e.initialized) e.graph.reset();
                    e.valid = false;
                    return;
                }
            }
        }

        pub fn find(self: *Self, key: Key) ?*Entry {
            for (&self.entries) |*e| {
                if (e.valid and std.meta.eql(e.key, key)) {
                    self.clock += 1;
                    e.last_used = self.clock;
                    return e;
                }
            }
            return null;
        }

        pub fn totalVramBytes(self: *const Self) u64 {
            var total: u64 = 0;
            for (&self.entries) |*e| {
                if (e.initialized) total += e.graph.vramBytes();
            }
            return total;
        }

        pub fn acquire(
            self: *Self,
            allocator: std.mem.Allocator,
            device: hal.DeviceHAL,
            dev_idx: u32,
            key: Key,
            is_hit: *bool,
        ) !*Entry {
            self.clock += 1;
            var empty_reuse: ?*Entry = null;
            var empty_uninit: ?*Entry = null;
            var oldest: ?*Entry = null;

            for (&self.entries) |*e| {
                if (e.valid) {
                    if (std.meta.eql(e.key, key)) {
                        e.last_used = self.clock;
                        is_hit.* = true;
                        return e;
                    }
                    if (oldest == null or e.last_used < oldest.?.last_used) {
                        oldest = e;
                    }
                } else if (e.initialized and e.graph.dev_idx == dev_idx) {
                    if (empty_reuse == null) empty_reuse = e;
                } else if (empty_uninit == null) {
                    empty_uninit = e;
                }
            }

            const dst = empty_reuse orelse empty_uninit orelse oldest.?;
            if (dst.initialized) {
                if (dst.graph.dev_idx == dev_idx) {
                    dst.graph.reset();
                } else {
                    dst.graph.deinit();
                    dst.initialized = false;
                    dst.graph = try AqlGraph.init(allocator, device, dev_idx, ka_cap);
                    dst.initialized = true;
                }
            } else {
                dst.graph = try AqlGraph.init(allocator, device, dev_idx, ka_cap);
                dst.initialized = true;
            }
            dst.key = key;
            dst.last_used = self.clock;
            dst.valid = true;
            is_hit.* = false;
            return dst;
        }
    };
}

/// Coordinates multi-rank lookup, capture, abort-cleanup, and end+patch across
/// `0..world` `AqlGraphCache` instances so callers avoid duplicating TP boilerplate.
pub fn MultiRankCapture(comptime max_world: usize, comptime CacheType: type) type {
    return struct {
        const Self = @This();
        pub const Entry = CacheType.Entry;

        entries: [max_world]*Entry = undefined,
        capturing: [max_world]bool = @splat(false),
        active: bool = false,
        world: usize = 0,

        pub fn prepare(
            self: *Self,
            allocator: std.mem.Allocator,
            device: hal.DeviceHAL,
            caches: []const *CacheType,
            queues: []const hal.QueueHandle,
            dev_idxs: []const u32,
            key: anytype,
        ) !bool {
            const w = caches.len;
            std.debug.assert(w > 0 and w <= max_world and queues.len >= w and dev_idxs.len >= w);
            self.world = w;
            var all_hit = true;
            for (0..w) |r| {
                if (caches[r].find(key)) |entry| {
                    self.entries[r] = entry;
                } else {
                    all_hit = false;
                }
            }
            if (all_hit) return true;

            self.active = true;
            errdefer self.abort(device, queues, caches);
            for (0..w) |r| {
                const gc = caches[r];
                if (gc.find(key)) |stale| gc.invalidate(stale);
                var hit_r = false;
                self.entries[r] = try gc.acquire(allocator, device, dev_idxs[r], key, &hit_r);
                try device.beginGraphCapture(queues[r], &self.entries[r].graph);
                self.capturing[r] = true;
            }
            return false;
        }

        pub fn abort(
            self: *Self,
            device: hal.DeviceHAL,
            queues: []const hal.QueueHandle,
            caches: []const *CacheType,
        ) void {
            if (!self.active) return;
            for (0..self.world) |r| {
                if (self.capturing[r]) {
                    device.endGraphCapture(queues[r]) catch {};
                    caches[r].invalidate(self.entries[r]);
                    self.capturing[r] = false;
                }
            }
            self.active = false;
        }

        pub fn endAndPatchAll(
            self: *Self,
            device: hal.DeviceHAL,
            queues: []const hal.QueueHandle,
            rank_ctxs: []const PatchContext,
        ) hal.Error!void {
            std.debug.assert(self.active and rank_ctxs.len >= self.world);
            for (0..self.world) |r| {
                try device.endGraphCapture(queues[r]);
                self.capturing[r] = false;
                self.entries[r].graph.applyPatchContext(rank_ctxs[r]);
            }
            self.active = false;
        }
    };
}

pub const RankCaptureTarget = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    queue: hal.QueueHandle,
};

fn unwrapGraphPtr(g: anytype) *const AqlGraph {
    return switch (@typeInfo(@TypeOf(g))) {
        .optional => g.?,
        .pointer => g,
        else => @compileError("expected *AqlGraph, *const AqlGraph, or ?*AqlGraph"),
    };
}

pub fn endMultiRankCapture(
    targets: []const RankCaptureTarget,
    capturing: []bool,
) hal.Error!void {
    std.debug.assert(capturing.len >= targets.len);
    for (targets, 0..) |t, r| {
        try t.device.endGraphCapture(t.queue);
        capturing[r] = false;
    }
}

pub fn validateMultiRankGraphsNonEmpty(
    graphs: anytype,
    strict_zero_eager: bool,
) hal.Error!void {
    if (!strict_zero_eager) return;
    for (graphs) |g| {
        const ug = unwrapGraphPtr(g);
        if (!ug.hasRecordedOps()) return error.EagerDecodeForbidden;
    }
}

pub fn replayMultiRankGraphs(
    targets: []const RankCaptureTarget,
    graphs: anytype,
    sigs: ?[]hal.Signal,
    submitted_work: []bool,
    strict_zero_eager: bool,
) hal.Error!void {
    std.debug.assert(graphs.len >= targets.len and submitted_work.len >= targets.len);
    if (sigs) |s| std.debug.assert(s.len >= targets.len);
    try validateMultiRankGraphsNonEmpty(graphs[0..targets.len], strict_zero_eager);
    for (targets, 0..) |t, r| {
        submitted_work[r] = true;
        try t.device.replayGraph(t.queue, unwrapGraphPtr(graphs[r]), if (sigs) |s| &s[r] else null);
    }
}

pub fn endAndReplayMultiRankGraphs(
    targets: []const RankCaptureTarget,
    capturing: []bool,
    graphs: anytype,
    sigs: ?[]hal.Signal,
    submitted_work: []bool,
    strict_zero_eager: bool,
) hal.Error!void {
    try endMultiRankCapture(targets, capturing);
    try replayMultiRankGraphs(targets, graphs, sigs, submitted_work, strict_zero_eager);
}

/// Fixed-capacity LRU cache of segmented `AqlGraph` plans (used when a forward
/// step must pause mid-model for host work such as `expert_pager` staging).
/// Allocates segment BOs lazily per segment and zero-allocates when unused.
pub fn SplitGraphCache(comptime Key: type, comptime max_plans: usize, comptime seg_ka_cap: usize) type {
    return struct {
        const Self = @This();

        pub const Plan = struct {
            valid: bool = false,
            key: Key = undefined,
            last_used: u64 = 0,
            dev_idx: u32 = 0,
            segs: []?AqlGraph = &.{},

            pub fn hasPackets(self: *const Plan, seg_idx: usize) bool {
                if (seg_idx >= self.segs.len) return false;
                if (self.segs[seg_idx]) |*g| return g.packets.items.len > 0 or g.fallback_ops.items.len > 0;
                return false;
            }

            pub fn segGraph(self: *Plan, seg_idx: usize) ?*AqlGraph {
                if (seg_idx >= self.segs.len) return null;
                if (self.segs[seg_idx]) |*g| return g;
                return null;
            }

            pub fn firstPopulatedGraph(self: *const Plan) ?*const AqlGraph {
                for (self.segs) |*sg| {
                    if (sg.*) |*g| {
                        if (g.packets.items.len > 0 or g.fallback_ops.items.len > 0) return g;
                    }
                }
                return null;
            }
        };

        plans: [max_plans]Plan = @splat(.{}),
        clock: u64 = 0,

        fn deinitPlanSegs(allocator: std.mem.Allocator, p: *Plan) void {
            for (p.segs) |*sg| {
                if (sg.*) |*g| {
                    g.deinit();
                    sg.* = null;
                }
            }
            if (p.segs.len > 0) {
                allocator.free(p.segs);
                p.segs = &.{};
            }
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            for (&self.plans) |*p| {
                deinitPlanSegs(allocator, p);
                p.valid = false;
            }
        }

        pub fn invalidate(self: *Self, target: *const Plan) void {
            for (&self.plans) |*p| {
                if (@intFromPtr(p) == @intFromPtr(target)) {
                    for (p.segs) |*sg| {
                        if (sg.*) |*g| g.reset();
                    }
                    p.valid = false;
                    return;
                }
            }
        }

        pub fn totalVramBytes(self: *const Self) u64 {
            var total: u64 = 0;
            for (&self.plans) |*p| {
                for (p.segs) |*sg| {
                    if (sg.*) |*g| total += g.vramBytes();
                }
            }
            return total;
        }

        pub fn acquirePlan(
            self: *Self,
            allocator: std.mem.Allocator,
            dev_idx: u32,
            key: Key,
            num_segs: usize,
            is_hit: *bool,
        ) !*Plan {
            self.clock += 1;
            var empty_reuse: ?*Plan = null;
            var empty_uninit: ?*Plan = null;
            var oldest: ?*Plan = null;

            for (&self.plans) |*p| {
                if (p.valid) {
                    if (std.meta.eql(p.key, key) and p.segs.len == num_segs and p.dev_idx == dev_idx) {
                        p.last_used = self.clock;
                        is_hit.* = true;
                        return p;
                    }
                    if (oldest == null or p.last_used < oldest.?.last_used) {
                        oldest = p;
                    }
                } else if (p.segs.len == num_segs and p.dev_idx == dev_idx) {
                    if (empty_reuse == null) empty_reuse = p;
                } else if (empty_uninit == null) {
                    empty_uninit = p;
                }
            }

            const dst = empty_reuse orelse empty_uninit orelse oldest.?;
            if (dst.segs.len == num_segs and dst.dev_idx == dev_idx) {
                for (dst.segs) |*sg| {
                    if (sg.*) |*g| g.reset();
                }
            } else {
                deinitPlanSegs(allocator, dst);
                dst.segs = try allocator.alloc(?AqlGraph, num_segs);
                @memset(dst.segs, null);
                dst.dev_idx = dev_idx;
            }
            dst.key = key;
            dst.last_used = self.clock;
            dst.valid = true;
            is_hit.* = false;
            return dst;
        }

        pub fn ensureSegGraph(
            plan: *Plan,
            seg_idx: usize,
            allocator: std.mem.Allocator,
            device: hal.DeviceHAL,
        ) hal.Error!*AqlGraph {
            std.debug.assert(seg_idx < plan.segs.len);
            if (plan.segs[seg_idx]) |*g| {
                g.reset();
                return g;
            }
            plan.segs[seg_idx] = try AqlGraph.init(allocator, device, plan.dev_idx, seg_ka_cap);
            return &(plan.segs[seg_idx].?);
        }

        pub fn allHavePackets(plans: []const ?*Plan, seg_idx: usize) bool {
            for (plans) |p_opt| {
                const p = p_opt orelse return false;
                if (!p.hasPackets(seg_idx)) return false;
            }
            return true;
        }

        pub fn beginSegmentCapture(
            plans: []const ?*Plan,
            seg_idx: usize,
            targets: []const RankCaptureTarget,
            capturing: []bool,
            out_graphs: anytype,
        ) hal.Error!void {
            std.debug.assert(targets.len >= plans.len and capturing.len >= plans.len and out_graphs.len >= plans.len);
            for (plans, 0..) |p_opt, r| {
                const t = targets[r];
                const g = try ensureSegGraph(p_opt.?, seg_idx, t.allocator, t.device);
                try t.device.beginGraphCapture(t.queue, g);
                capturing[r] = true;
                out_graphs[r] = g;
            }
        }

        pub fn finishStepSink(
            rep_plan: ?*const Plan,
            graph_sink_opt: *?GraphCaptureSink,
            split_any_cap: bool,
        ) hal.Error!void {
            if (graph_sink_opt.*) |*gs| {
                const rep_g = if (rep_plan) |sp| sp.firstPopulatedGraph() else null;
                if (rep_g) |g| {
                    _ = try gs.markReplayed(g, split_any_cap);
                } else if (gs.mode == .strict_zero_eager) {
                    return error.EagerDecodeForbidden;
                }
            }
        }
    };
}

pub fn applyPatchesToSliceWithContext(
    hp: [*]u8,
    patches: []const PatchSlot,
    bank_patches: []const BankVaPatch,
    ctx: PatchContext,
) void {
    if (patches.len == 0 and bank_patches.len == 0) return;
    for (patches) |slot| {
        const si: usize = slot.seq_idx;
        switch (slot.kind) {
            .pos_u32 => std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], ctx.pos_per_seq[si], .little),
            .tok_len_u32 => {
                const len_i: u32 = if (ctx.tok_len_per_seq) |tl| tl[si] else 1;
                std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], len_i, .little);
            },
            .seq_len_u32 => {
                const len_i: u32 = if (ctx.tok_len_per_seq) |tl| tl[si] else 1;
                std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], ctx.pos_per_seq[si] + len_i, .little);
            },
            .last_pos_u32 => {
                const len_i: u32 = if (ctx.tok_len_per_seq) |tl| tl[si] else 1;
                std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], ctx.pos_per_seq[si] + len_i - 1, .little);
            },
            .rand_f32 => std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], @bitCast(ctx.rand_per_seq[si]), .little),
            .ple_e_va_u64 => std.mem.writeInt(u64, hp[slot.kernarg_off..][0..8], ctx.ple_base_va + @as(u64, si) * ctx.ple_stride_bytes, .little),
            .base_bank_u32 => std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], ctx.base_bank, .little),
            .rope_delta_i32 => {
                const d_i: i32 = if (ctx.rope_delta_per_seq) |rd| rd[si] else 0;
                std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], @bitCast(d_i), .little);
            },
            .tok_u32 => {
                const t_i: u32 = if (ctx.tok_per_seq) |tp| tp[si] else 0;
                std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], t_i, .little);
            },
            .temp_f32 => {
                const v: f32 = if (ctx.temp_per_seq) |s| s[si] else 1.0;
                std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], @bitCast(v), .little);
            },
            .top_p_f32 => {
                const v: f32 = if (ctx.top_p_per_seq) |s| s[si] else 1.0;
                std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], @bitCast(v), .little);
            },
            .top_k_u32 => {
                const v: u32 = if (ctx.top_k_per_seq) |s| s[si] else 0;
                std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], v, .little);
            },
            .glp_alphas_va_u64 => {
                if (ctx.glp_alphas_va != 0) {
                    std.mem.writeInt(u64, hp[slot.kernarg_off..][0..8], ctx.glp_alphas_va, .little);
                }
            },
            .glp_masks_va_u64 => {
                if (ctx.glp_masks_va != 0) {
                    std.mem.writeInt(u64, hp[slot.kernarg_off..][0..8], ctx.glp_masks_va, .little);
                }
            },
            .spec_anchor_tok_u32 => {
                if (ctx.spec_anchor_tok_per_seq) |s| {
                    if (si < s.len) {
                        std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], s[si], .little);
                    }
                }
            },
            .spec_seed_u64 => {
                if (ctx.spec_seed_per_seq) |s| {
                    if (si < s.len) {
                        std.mem.writeInt(u64, hp[slot.kernarg_off..][0..8], s[si], .little);
                    }
                }
            },
            .spec_block_mask_va_u64 => {
                if (ctx.spec_block_mask_va) |va| {
                    std.mem.writeInt(u64, hp[slot.kernarg_off..][0..8], va, .little);
                }
            },
            .spec_active_k_u32 => {
                if (ctx.spec_active_k_per_seq) |s| {
                    if (si < s.len) {
                        std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], s[si], .little);
                    }
                }
            },
            .spec_bank_idx_u32 => {
                if (ctx.spec_bank_idx_per_seq) |s| {
                    if (si < s.len) {
                        std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], s[si], .little);
                    }
                }
            },
            .pp_seq_u32 => {
                if (ctx.pp_seq != 0) {
                    std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], ctx.pp_seq, .little);
                }
            },
            .pp_slot_u32 => {
                if (ctx.pp_seq != 0) {
                    std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], ctx.pp_slot, .little);
                }
            },
            .pp_stage_va_u64 => {
                const va = if (si == 1) ctx.pp_out_stage_va else ctx.pp_in_stage_va;
                if (va != 0) {
                    std.mem.writeInt(u64, hp[slot.kernarg_off..][0..8], va, .little);
                }
            },
            .pp_flag_va_u64 => {
                const va = if (si == 1) ctx.pp_out_flag_va else ctx.pp_in_flag_va;
                if (va != 0) {
                    std.mem.writeInt(u64, hp[slot.kernarg_off..][0..8], va, .little);
                }
            },
            .y_va_u64, .uv_va_u64 => {},
        }
    }
    for (bank_patches) |bp| {
        if (bp.num_banks == 0) continue;
        const nb: usize = bp.num_banks;
        const cnt: usize = bp.count;
        for (0..cnt) |ti| {
            const bi = (@as(usize, ctx.base_bank) + ti) % nb;
            std.mem.writeInt(u64, hp[bp.kernarg_off + ti * 8 ..][0..8], bp.vas[bi], .little);
        }
    }
    if (@import("builtin").cpu.arch == .x86_64) {
        asm volatile ("sfence" ::: .{ .memory = true });
    } else {
        asm volatile ("" ::: .{ .memory = true });
    }
}

pub fn applyPatchesToSlice(
    hp: [*]u8,
    patches: []const PatchSlot,
    pos_per_seq: []const u32,
    rand_per_seq: []const f32,
) void {
    applyPatchesToSliceWithContext(hp, patches, &.{}, .{
        .pos_per_seq = pos_per_seq,
        .rand_per_seq = rand_per_seq,
    });
}

pub fn applyPatchesToSliceEx(
    hp: [*]u8,
    patches: []const PatchSlot,
    pos_per_seq: []const u32,
    rand_per_seq: []const f32,
    ple_base_va: u64,
    ple_stride_bytes: u64,
) void {
    applyPatchesToSliceWithContext(hp, patches, &.{}, .{
        .pos_per_seq = pos_per_seq,
        .rand_per_seq = rand_per_seq,
        .ple_base_va = ple_base_va,
        .ple_stride_bytes = ple_stride_bytes,
    });
}

pub fn applyPatchesToSliceExWithLen(
    hp: [*]u8,
    patches: []const PatchSlot,
    pos_per_seq: []const u32,
    tok_len_per_seq: ?[]const u32,
    rand_per_seq: []const f32,
    ple_base_va: u64,
    ple_stride_bytes: u64,
) void {
    applyPatchesToSliceWithContext(hp, patches, &.{}, .{
        .pos_per_seq = pos_per_seq,
        .tok_len_per_seq = tok_len_per_seq,
        .rand_per_seq = rand_per_seq,
        .ple_base_va = ple_base_va,
        .ple_stride_bytes = ple_stride_bytes,
    });
}

pub fn applyPatchesToSliceExWithLenAndBank(
    hp: [*]u8,
    patches: []const PatchSlot,
    bank_patches: []const BankVaPatch,
    pos_per_seq: []const u32,
    tok_len_per_seq: ?[]const u32,
    rand_per_seq: []const f32,
    ple_base_va: u64,
    ple_stride_bytes: u64,
    base_bank: u32,
) void {
    applyPatchesToSliceWithContext(hp, patches, bank_patches, .{
        .pos_per_seq = pos_per_seq,
        .tok_len_per_seq = tok_len_per_seq,
        .rand_per_seq = rand_per_seq,
        .ple_base_va = ple_base_va,
        .ple_stride_bytes = ple_stride_bytes,
        .base_bank = base_bank,
    });
}

pub fn applyVisionPatchesToSlice(
    hp: [*]u8,
    patches: []const PatchSlot,
    planes: []const VisionPlaneVas,
) void {
    if (patches.len == 0) return;
    for (patches) |slot| {
        const si: usize = slot.seq_idx;
        if (si >= planes.len) continue;
        switch (slot.kind) {
            .y_va_u64 => std.mem.writeInt(u64, hp[slot.kernarg_off..][0..8], planes[si].y_va, .little),
            .uv_va_u64 => std.mem.writeInt(u64, hp[slot.kernarg_off..][0..8], planes[si].uv_va, .little),
            else => {},
        }
    }
    if (@import("builtin").cpu.arch == .x86_64) {
        asm volatile ("sfence" ::: .{ .memory = true });
    } else {
        asm volatile ("" ::: .{ .memory = true });
    }
}

test "aql_graph kernarg allocation, patching, and reset" {
    var backing: [512]u8 align(64) = @splat(0);
    var ka_pos: usize = 0;
    const allocFn = struct {
        fn next(pos: *usize, cap: usize, sz: usize) hal.Error!usize {
            const aligned = (sz + 63) & ~@as(usize, 63);
            if (pos.* + aligned > cap) return error.OutOfMemory;
            const o = pos.*;
            pos.* += aligned;
            return o;
        }
    }.next;

    const off0 = try allocFn(&ka_pos, backing.len, 100);
    try std.testing.expectEqual(@as(usize, 0), off0);
    try std.testing.expectEqual(@as(usize, 128), ka_pos);

    const off1 = try allocFn(&ka_pos, backing.len, 256);
    try std.testing.expectEqual(@as(usize, 128), off1);
    try std.testing.expectEqual(@as(usize, 384), ka_pos);

    try std.testing.expectError(error.OutOfMemory, allocFn(&ka_pos, backing.len, 129));

    const patches = [_]PatchSlot{
        .{ .kernarg_off = 12, .seq_idx = 0, .kind = .pos_u32 },
        .{ .kernarg_off = 16, .seq_idx = 0, .kind = .seq_len_u32 },
        .{ .kernarg_off = 20, .seq_idx = 0, .kind = .last_pos_u32 },
        .{ .kernarg_off = @intCast(off1 + 8), .seq_idx = 1, .kind = .rand_f32 },
        .{ .kernarg_off = 24, .seq_idx = 3, .kind = .ple_e_va_u64 },
    };
    const positions = [_]u32{ 41, 99 };
    const rands = [_]f32{ 0.125, 0.75 };
    applyPatchesToSliceEx(&backing, &patches, &positions, &rands, 0x1000_0000, 0x200);

    try std.testing.expectEqual(@as(u32, 41), std.mem.readInt(u32, backing[12..16], .little));
    try std.testing.expectEqual(@as(u32, 42), std.mem.readInt(u32, backing[16..20], .little));
    try std.testing.expectEqual(@as(u32, 41), std.mem.readInt(u32, backing[20..24], .little));
    const got_rand: f32 = @bitCast(std.mem.readInt(u32, backing[off1 + 8 ..][0..4], .little));
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), got_rand, 1e-6);
    try std.testing.expectEqual(@as(u64, 0x1000_0600), std.mem.readInt(u64, backing[24..32], .little));

    const tok_lens = [_]u32{ 3, 2 };
    applyPatchesToSliceExWithLen(&backing, &patches, &positions, &tok_lens, &rands, 0x1000_0000, 0x200);
    try std.testing.expectEqual(@as(u32, 41), std.mem.readInt(u32, backing[12..16], .little));
    try std.testing.expectEqual(@as(u32, 44), std.mem.readInt(u32, backing[16..20], .little));
    try std.testing.expectEqual(@as(u32, 43), std.mem.readInt(u32, backing[20..24], .little));

    // Simulate reset + reuse
    ka_pos = 0;
    const off_reset = try allocFn(&ka_pos, backing.len, 64);
    try std.testing.expectEqual(@as(usize, 0), off_reset);
}

test "AqlGraphCache reuses graph.reset on LRU eviction and invalidation" {
    const MockHal = struct {
        alloc_calls: usize = 0,
        free_calls: usize = 0,
        allocator: std.mem.Allocator,

        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.alloc_calls += 1;
            const buf = self.allocator.alloc(u8, bytes) catch return error.OutOfMemory;
            return .{
                .va = @intFromPtr(buf.ptr),
                .size = bytes,
                .handle = self.alloc_calls,
                .host_ptr = buf.ptr,
                .kind = kind,
                .dev_idx = dev,
            };
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.free_calls += 1;
            const sl = buf.host_ptr.?[0..@intCast(buf.size)];
            self.allocator.free(sl);
        }
        fn unimplInit(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn unimplDeinit(_: *anyopaque) void {}
        fn unimplImport(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn unimplPeer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            unreachable;
        }
        fn unimplLoad(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            unreachable;
        }
        fn unimplKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            unreachable;
        }
        fn unimplCreateQ(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            unreachable;
        }
        fn unimplDestroyQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplSubmit(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn unimplSubmitEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
            unreachable;
        }
        fn unimplFlush(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn unimplWait(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
            unreachable;
        }
        fn unimplPoll(_: *anyopaque, _: *const hal.Signal) bool {
            unreachable;
        }
        fn unimplCopyA(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn unimplCopyBA(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn unimplCopyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {
            unreachable;
        }
        fn unimplCopyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {
            unreachable;
        }
        fn unimplAllocSig(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            unreachable;
        }
        fn unimplFreeSig(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn unimplSimd(_: *anyopaque, _: u32) u32 {
            return 64;
        }
        fn unimplGfx(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn unimplBegin(_: *anyopaque, _: hal.QueueHandle, _: *AqlGraph) hal.Error!void {
            unreachable;
        }
        fn unimplEnd(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {
            unreachable;
        }
        fn unimplReplay(_: *anyopaque, _: hal.QueueHandle, _: *const AqlGraph, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
    };

    var mock = MockHal{ .allocator = std.testing.allocator };
    const vt = hal.DeviceHAL.VTable{
        .initDevices = MockHal.unimplInit,
        .deinit = MockHal.unimplDeinit,
        .allocMem = MockHal.allocMem,
        .importDmabuf = MockHal.unimplImport,
        .freeMem = MockHal.freeMem,
        .enablePeerAccess = MockHal.unimplPeer,
        .loadHsaco = MockHal.unimplLoad,
        .getKernel = MockHal.unimplKernel,
        .createQueue = MockHal.unimplCreateQ,
        .destroyQueue = MockHal.unimplDestroyQ,
        .submitKernel = MockHal.unimplSubmit,
        .submitKernelEx = MockHal.unimplSubmitEx,
        .flushQueue = MockHal.unimplFlush,
        .submitBarrier = MockHal.unimplBarrier,
        .waitSignal = MockHal.unimplWait,
        .pollSignal = MockHal.unimplPoll,
        .submitCopyAsync = MockHal.unimplCopyA,
        .submitCopyBatchAsync = MockHal.unimplCopyBA,
        .copyH2D = MockHal.unimplCopyH2D,
        .copyD2H = MockHal.unimplCopyD2H,
        .allocSignal = MockHal.unimplAllocSig,
        .freeSignal = MockHal.unimplFreeSig,
        .simdCount = MockHal.unimplSimd,
        .gfxTarget = MockHal.unimplGfx,
        .beginGraphCapture = MockHal.unimplBegin,
        .endGraphCapture = MockHal.unimplEnd,
        .replayGraph = MockHal.unimplReplay,
    };
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &vt };

    const Cache = AqlGraphCache(u32, 2, 4096);
    var cache: Cache = .{};
    defer cache.deinit();

    var hit = false;
    const e1 = try cache.acquire(std.testing.allocator, dev, 0, 10, &hit);
    try std.testing.expect(!hit);
    _ = try e1.graph.allocKernarg(128);
    try std.testing.expectEqual(@as(usize, 1), mock.alloc_calls);

    const e2 = try cache.acquire(std.testing.allocator, dev, 0, 20, &hit);
    try std.testing.expect(!hit);
    try std.testing.expectEqual(@as(usize, 2), mock.alloc_calls);

    // Hit key 10 so key 20 becomes LRU
    const e1_hit = try cache.acquire(std.testing.allocator, dev, 0, 10, &hit);
    try std.testing.expect(hit);
    try std.testing.expectEqual(e1, e1_hit);

    // Acquire key 30 -> evicts key 20, reuses e2 via reset() without allocMem/freeMem
    const e3 = try cache.acquire(std.testing.allocator, dev, 0, 30, &hit);
    try std.testing.expect(!hit);
    try std.testing.expectEqual(e2, e3);
    try std.testing.expectEqual(@as(usize, 2), mock.alloc_calls);
    try std.testing.expectEqual(@as(usize, 0), mock.free_calls);

    // Invalidate e1 -> keeps BO, reuses on next acquire
    cache.invalidate(e1);
    const e4 = try cache.acquire(std.testing.allocator, dev, 0, 40, &hit);
    try std.testing.expect(!hit);
    try std.testing.expectEqual(e1, e4);
    try std.testing.expectEqual(@as(usize, 0), e4.graph.kernarg_pos);
    try std.testing.expectEqual(@as(usize, 2), mock.alloc_calls);
    try std.testing.expectEqual(@as(usize, 0), mock.free_calls);

    cache.deinit();
    try std.testing.expectEqual(@as(usize, 2), mock.free_calls);

    // Phase marks & totalVramBytes check reusing mock HAL
    {
        const PhaseCache = AqlGraphCache(u32, 2, 1024);
        var pcache: PhaseCache = .{};
        defer pcache.deinit();
        var phit = false;
        const pent = try pcache.acquire(std.testing.allocator, dev, 0, 7, &phit);
        try std.testing.expectEqual(@as(u64, 4096), pcache.totalVramBytes());
        try pent.graph.markPhase(1); // no packets yet -> ignored
        try std.testing.expectEqual(@as(usize, 0), pent.graph.phase_marks.items.len);

        const zero_pkt: RawAqlPacket = @splat(0);
        try pent.graph.packets.append(std.testing.allocator, zero_pkt);
        try pent.graph.markPhase(2);
        try pent.graph.markPhase(3); // same pkt_idx=0 overwrites
        try pent.graph.packets.append(std.testing.allocator, zero_pkt);
        try pent.graph.markPhase(5);
        try std.testing.expectEqual(@as(usize, 2), pent.graph.phase_marks.items.len);
        try std.testing.expectEqual(@as(u32, 0), pent.graph.phase_marks.items[0].pkt_idx);
        try std.testing.expectEqual(@as(u8, 3), pent.graph.phase_marks.items[0].phase_id);
        try std.testing.expectEqual(@as(u32, 1), pent.graph.phase_marks.items[1].pkt_idx);
        try std.testing.expectEqual(@as(u8, 5), pent.graph.phase_marks.items[1].phase_id);

        pent.graph.reset();
        try std.testing.expectEqual(@as(usize, 0), pent.graph.phase_marks.items.len);
    }
}

test "applyPatchesToSliceWithContext handles rope_delta_i32, tok_u32, seq_len_u32, last_pos_u32, and bank_patches" {
    var ka: [128]u8 = @splat(0);
    const patches = [_]PatchSlot{
        .{ .seq_idx = 0, .kernarg_off = 0, .kind = .pos_u32 },
        .{ .seq_idx = 1, .kernarg_off = 4, .kind = .seq_len_u32 },
        .{ .seq_idx = 1, .kernarg_off = 8, .kind = .last_pos_u32 },
        .{ .seq_idx = 0, .kernarg_off = 12, .kind = .rope_delta_i32 },
        .{ .seq_idx = 1, .kernarg_off = 16, .kind = .rope_delta_i32 },
        .{ .seq_idx = 0, .kernarg_off = 20, .kind = .tok_u32 },
        .{ .seq_idx = 1, .kernarg_off = 24, .kind = .ple_e_va_u64 },
        .{ .seq_idx = 0, .kernarg_off = 32, .kind = .base_bank_u32 },
    };
    const bank_patches = [_]BankVaPatch{
        .{
            .kernarg_off = 40,
            .count = 3,
            .num_banks = 4,
            .vas = .{ 0x1000, 0x2000, 0x3000, 0x4000, 0, 0, 0, 0 },
        },
    };
    const pos = [_]u32{ 128, 255 };
    const tok_lens = [_]u32{ 1, 4 };
    const deltas = [_]i32{ -17, 42 };
    const toks = [_]u32{998877};
    applyPatchesToSliceWithContext(&ka, &patches, &bank_patches, .{
        .pos_per_seq = &pos,
        .tok_len_per_seq = &tok_lens,
        .rand_per_seq = &.{ 0.1, 0.2 },
        .rope_delta_per_seq = &deltas,
        .tok_per_seq = &toks,
        .ple_base_va = 0x500000,
        .ple_stride_bytes = 0x1000,
        .base_bank = 3,
    });
    try std.testing.expectEqual(@as(u32, 128), std.mem.readInt(u32, ka[0..4], .little));
    try std.testing.expectEqual(@as(u32, 259), std.mem.readInt(u32, ka[4..8], .little));
    try std.testing.expectEqual(@as(u32, 258), std.mem.readInt(u32, ka[8..12], .little));
    try std.testing.expectEqual(@as(i32, -17), @as(i32, @bitCast(std.mem.readInt(u32, ka[12..16], .little))));
    try std.testing.expectEqual(@as(i32, 42), @as(i32, @bitCast(std.mem.readInt(u32, ka[16..20], .little))));
    try std.testing.expectEqual(@as(u32, 998877), std.mem.readInt(u32, ka[20..24], .little));
    try std.testing.expectEqual(@as(u64, 0x501000), std.mem.readInt(u64, ka[24..32], .little));
    try std.testing.expectEqual(@as(u32, 3), std.mem.readInt(u32, ka[32..36], .little));
    // base_bank=3 modulo 4: banks [3, 0, 1]
    try std.testing.expectEqual(@as(u64, 0x4000), std.mem.readInt(u64, ka[40..48], .little));
    try std.testing.expectEqual(@as(u64, 0x1000), std.mem.readInt(u64, ka[48..56], .little));
    try std.testing.expectEqual(@as(u64, 0x2000), std.mem.readInt(u64, ka[56..64], .little));
}

test "MultiRankCapture and SplitGraphCache manage capture, patch, eviction, and cleanup" {
    const MockHal = struct {
        allocator: std.mem.Allocator,
        allocs: std.ArrayList([]align(64) u8) = .empty,
        begin_calls: usize = 0,
        end_calls: usize = 0,

        fn allocMem(ctx: *anyopaque, dev: u32, size: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const mem = self.allocator.alignedAlloc(u8, .fromByteUnits(64), size) catch return error.OutOfMemory;
            @memset(mem, 0);
            try self.allocs.append(self.allocator, mem);
            return .{ .handle = @intFromPtr(mem.ptr), .va = @intFromPtr(mem.ptr), .size = size, .host_ptr = mem.ptr, .kind = kind, .dev_idx = dev };
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            for (self.allocs.items, 0..) |m, idx| {
                if (@intFromPtr(m.ptr) == buf.handle) {
                    self.allocator.free(m);
                    _ = self.allocs.swapRemove(idx);
                    return;
                }
            }
        }
        fn beginCap(ctx: *anyopaque, _: hal.QueueHandle, _: *AqlGraph) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.begin_calls += 1;
        }
        fn endCap(ctx: *anyopaque, _: hal.QueueHandle) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.end_calls += 1;
        }
        fn unimplInit(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn unimplDeinit(_: *anyopaque) void {}
        fn unimplImport(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn unimplPeer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            return 0;
        }
        fn unimplLoad(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            unreachable;
        }
        fn unimplKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            unreachable;
        }
        fn unimplCreateQ(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            unreachable;
        }
        fn unimplDestroyQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplSubmit(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn unimplSubmitEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn unimplFlush(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn unimplWait(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn unimplPoll(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn unimplCopyA(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn unimplCopyBA(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn unimplCopyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn unimplCopyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {}
        fn unimplAllocSig(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            unreachable;
        }
        fn unimplFreeSig(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn unimplSimd(_: *anyopaque, _: u32) u32 {
            return 64;
        }
        fn unimplGfx(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn unimplReplay(_: *anyopaque, _: hal.QueueHandle, _: *const AqlGraph, _: ?*hal.Signal) hal.Error!void {}
    };

    var mock = MockHal{ .allocator = std.testing.allocator };
    defer {
        for (mock.allocs.items) |m| std.testing.allocator.free(m);
        mock.allocs.deinit(std.testing.allocator);
    }
    const vt = hal.DeviceHAL.VTable{
        .initDevices = MockHal.unimplInit,
        .deinit = MockHal.unimplDeinit,
        .allocMem = MockHal.allocMem,
        .importDmabuf = MockHal.unimplImport,
        .freeMem = MockHal.freeMem,
        .enablePeerAccess = MockHal.unimplPeer,
        .loadHsaco = MockHal.unimplLoad,
        .getKernel = MockHal.unimplKernel,
        .createQueue = MockHal.unimplCreateQ,
        .destroyQueue = MockHal.unimplDestroyQ,
        .submitKernel = MockHal.unimplSubmit,
        .submitKernelEx = MockHal.unimplSubmitEx,
        .flushQueue = MockHal.unimplFlush,
        .submitBarrier = MockHal.unimplBarrier,
        .waitSignal = MockHal.unimplWait,
        .pollSignal = MockHal.unimplPoll,
        .submitCopyAsync = MockHal.unimplCopyA,
        .submitCopyBatchAsync = MockHal.unimplCopyBA,
        .copyH2D = MockHal.unimplCopyH2D,
        .copyD2H = MockHal.unimplCopyD2H,
        .allocSignal = MockHal.unimplAllocSig,
        .freeSignal = MockHal.unimplFreeSig,
        .simdCount = MockHal.unimplSimd,
        .gfxTarget = MockHal.unimplGfx,
        .beginGraphCapture = MockHal.beginCap,
        .endGraphCapture = MockHal.endCap,
        .replayGraph = MockHal.unimplReplay,
    };
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &vt };

    // MultiRankCapture test (TP=2)
    {
        const Cache = AqlGraphCache(u32, 4, 1024);
        var c0: Cache = .{};
        var c1: Cache = .{};
        defer c0.deinit();
        defer c1.deinit();
        const caches = [_]*Cache{ &c0, &c1 };
        const queues = [_]hal.QueueHandle{ .{ .dev_idx = 0, .idx = 0 }, .{ .dev_idx = 1, .idx = 0 } };
        const devs = [_]u32{ 0, 1 };

        var mrc: MultiRankCapture(2, Cache) = .{};
        try std.testing.expect(!try mrc.prepare(std.testing.allocator, dev, &caches, &queues, &devs, 42));
        try std.testing.expect(mrc.active);
        try std.testing.expectEqual(@as(usize, 2), mock.begin_calls);

        for (0..2) |r| {
            _ = try mrc.entries[r].graph.allocKernarg(16);
            try mrc.entries[r].graph.recordPatch(0, 0, .rope_delta_i32);
        }
        const ctx0 = PatchContext{ .pos_per_seq = &.{0}, .rope_delta_per_seq = &.{-5} };
        const ctx1 = PatchContext{ .pos_per_seq = &.{0}, .rope_delta_per_seq = &.{-5} };
        try mrc.endAndPatchAll(dev, &queues, &.{ ctx0, ctx1 });
        try std.testing.expect(!mrc.active);
        try std.testing.expectEqual(@as(usize, 2), mock.end_calls);
        for (0..2) |r| {
            const hp = mrc.entries[r].graph.kernarg_buf.host_ptr.?;
            try std.testing.expectEqual(@as(i32, -5), @as(i32, @bitCast(std.mem.readInt(u32, hp[0..4], .little))));
        }

        // Second prepare is all-hit
        try std.testing.expect(try mrc.prepare(std.testing.allocator, dev, &caches, &queues, &devs, 42));
        try std.testing.expectEqual(@as(usize, 2), mock.begin_calls);

        // Miss + abort invalidates cleanly
        try std.testing.expect(!try mrc.prepare(std.testing.allocator, dev, &caches, &queues, &devs, 99));
        mrc.abort(dev, &queues, &caches);
        try std.testing.expect(!mrc.active);
        try std.testing.expect(c0.find(99) == null);
        try std.testing.expect(c1.find(99) == null);
    }

    // SplitGraphCache test
    {
        const Split = SplitGraphCache(u32, 2, 1024);
        var sc: Split = .{};
        defer sc.deinit(std.testing.allocator);

        var hit = false;
        const p1 = try sc.acquirePlan(std.testing.allocator, 0, 1, 3, &hit);
        try std.testing.expect(!hit);
        try std.testing.expectEqual(@as(u64, 0), sc.totalVramBytes());
        try std.testing.expect(!p1.hasPackets(0));
        try std.testing.expect(p1.firstPopulatedGraph() == null);

        const g0 = try Split.ensureSegGraph(p1, 0, std.testing.allocator, dev);
        try g0.packets.append(std.testing.allocator, @splat(0));
        try std.testing.expect(p1.hasPackets(0));
        try std.testing.expect(p1.firstPopulatedGraph() != null);
        try std.testing.expect(!p1.hasPackets(1));
        try std.testing.expectEqual(@as(u64, 4096), sc.totalVramBytes());

        const p1_hit = try sc.acquirePlan(std.testing.allocator, 0, 1, 3, &hit);
        try std.testing.expect(hit);
        try std.testing.expectEqual(p1, p1_hit);

        const p2 = try sc.acquirePlan(std.testing.allocator, 0, 2, 3, &hit);
        try std.testing.expect(!hit);
        _ = p2;
        // Touch p1 again so p2 becomes LRU
        _ = try sc.acquirePlan(std.testing.allocator, 0, 1, 3, &hit);
        try std.testing.expect(hit);

        // Acquire key 3 -> evicts p2 and keeps p1 packets intact
        const p3 = try sc.acquirePlan(std.testing.allocator, 0, 3, 3, &hit);
        try std.testing.expect(!hit);
        try std.testing.expect(p1.hasPackets(0));
        try std.testing.expect(!p3.hasPackets(0));

        sc.invalidate(p1);
        try std.testing.expect(!p1.hasPackets(0));
        try std.testing.expect(p1.firstPopulatedGraph() == null);

        // Segment with fallback_ops only (HIP / CPU HAL) must also report hasPackets == true.
        const g1 = try Split.ensureSegGraph(p1, 1, std.testing.allocator, dev);
        try g1.fallback_ops.append(std.testing.allocator, .{ .copy = .{ .dst_va = 0, .src_va = 0, .nbytes = 0 } });
        try std.testing.expect(p1.hasPackets(1));
        try std.testing.expect(p1.firstPopulatedGraph() != null);
        sc.invalidate(p1);
        try std.testing.expect(!p1.hasPackets(1));
        try std.testing.expect(p1.firstPopulatedGraph() == null);
    }

    // Sampling patch kinds (.temp_f32, .top_p_f32, .top_k_u32) update kernarg bytes accurately.
    {
        var ka: [32]u8 = @splat(0);
        const patches = [_]PatchSlot{
            .{ .seq_idx = 0, .kernarg_off = 0, .kind = .rand_f32 },
            .{ .seq_idx = 0, .kernarg_off = 4, .kind = .temp_f32 },
            .{ .seq_idx = 0, .kernarg_off = 8, .kind = .top_p_f32 },
            .{ .seq_idx = 0, .kernarg_off = 12, .kind = .top_k_u32 },
        };
        applyPatchesToSliceWithContext(&ka, &patches, &.{}, .{
            .rand_per_seq = &.{0.375},
            .temp_per_seq = &.{0.85},
            .top_p_per_seq = &.{0.92},
            .top_k_per_seq = &.{40},
        });
        try std.testing.expectEqual(@as(f32, 0.375), @as(f32, @bitCast(std.mem.readInt(u32, ka[0..4], .little))));
        try std.testing.expectEqual(@as(f32, 0.85), @as(f32, @bitCast(std.mem.readInt(u32, ka[4..8], .little))));
        try std.testing.expectEqual(@as(f32, 0.92), @as(f32, @bitCast(std.mem.readInt(u32, ka[8..12], .little))));
        try std.testing.expectEqual(@as(u32, 40), std.mem.readInt(u32, ka[12..16], .little));
    }

    // 32-item QSA worst-case split segment capacity check (96 KiB arena supports 240 dispatches x 256B = 61,440B).
    {
        const Split32 = SplitGraphCache(u32, 4, 96 * 1024);
        var sc32: Split32 = .{};
        defer sc32.deinit(std.testing.allocator);

        var hit = false;
        const plan = try sc32.acquirePlan(std.testing.allocator, 0, 123, 3, &hit);
        try std.testing.expect(!hit);
        const seg_qsa = try Split32.ensureSegGraph(plan, 0, std.testing.allocator, dev);
        for (0..240) |_| {
            _ = try seg_qsa.allocKernarg(256);
        }
        try std.testing.expectEqual(@as(usize, 240 * 256), seg_qsa.kernarg_pos);
    }

    // Multi-rank split-graph helper checks (capture, strict zero-eager validation, replay, sink finish)
    {
        const zero_pkt: RawAqlPacket = @splat(0);
        const Split = SplitGraphCache(u32, 2, 1024);
        var sc0: Split = .{};
        defer sc0.deinit(std.testing.allocator);
        var sc1: Split = .{};
        defer sc1.deinit(std.testing.allocator);

        var hit = false;
        var plans = [_]?*Split.Plan{
            try sc0.acquirePlan(std.testing.allocator, 0, 7, 2, &hit),
            try sc1.acquirePlan(std.testing.allocator, 1, 7, 2, &hit),
        };
        try std.testing.expect(!Split.allHavePackets(&plans, 0));

        const targets = [_]RankCaptureTarget{
            .{ .allocator = std.testing.allocator, .device = dev, .queue = .{ .dev_idx = 0, .idx = 0 } },
            .{ .allocator = std.testing.allocator, .device = dev, .queue = .{ .dev_idx = 1, .idx = 0 } },
        };
        var capturing = [_]bool{ false, false };
        var graphs = [_]?*AqlGraph{ null, null };
        try Split.beginSegmentCapture(&plans, 0, &targets, &capturing, &graphs);
        try std.testing.expect(capturing[0] and capturing[1]);
        try std.testing.expect(graphs[0] != null and graphs[1] != null);

        try endMultiRankCapture(&targets, &capturing);
        try std.testing.expect(!capturing[0] and !capturing[1]);

        var submitted = [_]bool{ false, false };
        try std.testing.expectError(
            error.EagerDecodeForbidden,
            replayMultiRankGraphs(&targets, &graphs, null, &submitted, true),
        );
        try std.testing.expect(!submitted[0] and !submitted[1]);

        var sink_empty: ?GraphCaptureSink = try GraphCaptureSink.init(.strict_zero_eager, true);
        try std.testing.expectError(error.EagerDecodeForbidden, Split.finishStepSink(plans[0], &sink_empty, false));

        try graphs[0].?.packets.append(std.testing.allocator, zero_pkt);
        try graphs[1].?.packets.append(std.testing.allocator, zero_pkt);
        try std.testing.expect(Split.allHavePackets(&plans, 0));

        try replayMultiRankGraphs(&targets, &graphs, null, &submitted, true);
        try std.testing.expect(submitted[0] and submitted[1]);

        var sink_ok: ?GraphCaptureSink = try GraphCaptureSink.init(.strict_zero_eager, true);
        try Split.finishStepSink(plans[0], &sink_ok, true);
        try std.testing.expect(sink_ok.?.replayed);
    }
}

test "GraphCaptureSink zero-eager enforcement, ServeDecodePath, and vision y_va/uv_va patching" {
    try std.testing.expectError(error.EagerDecodeForbidden, GraphCaptureSink.init(.strict_zero_eager, false));

    const allow = try GraphCaptureSink.init(.allow_eager_fallback, false);
    try std.testing.expect(!allow.can_use_graph);

    const mega = GraphCaptureSink.forMegakernel(.strict_zero_eager);
    const mega_path = try mega.resolveServeDecodePath(0, 1);
    try std.testing.expect(mega_path.isZeroEager());
    try std.testing.expectEqual(DecodeDispatchMode.persistent_megakernel, mega_path.dispatchMode());

    var backing: [256]u8 align(64) = @splat(0);
    const v_patches = [_]PatchSlot{
        .{ .kernarg_off = 0, .seq_idx = 0, .kind = .y_va_u64 },
        .{ .kernarg_off = 8, .seq_idx = 0, .kind = .uv_va_u64 },
        .{ .kernarg_off = 64, .seq_idx = 1, .kind = .y_va_u64 },
        .{ .kernarg_off = 72, .seq_idx = 1, .kind = .uv_va_u64 },
    };
    const planes = [_]VisionPlaneVas{
        .{ .y_va = 0xCAFE_0000_1000, .uv_va = 0xCAFE_0000_9000 },
        .{ .y_va = 0xBEEF_0000_2000, .uv_va = 0xBEEF_0000_A000 },
    };
    applyVisionPatchesToSlice(&backing, &v_patches, &planes);
    try std.testing.expectEqual(@as(u64, 0xCAFE_0000_1000), std.mem.readInt(u64, backing[0..8], .little));
    try std.testing.expectEqual(@as(u64, 0xCAFE_0000_9000), std.mem.readInt(u64, backing[8..16], .little));
    try std.testing.expectEqual(@as(u64, 0xBEEF_0000_2000), std.mem.readInt(u64, backing[64..72], .little));
    try std.testing.expectEqual(@as(u64, 0xBEEF_0000_A000), std.mem.readInt(u64, backing[72..80], .little));

    var empty_graph = AqlGraph{
        .allocator = std.testing.allocator,
        .device = undefined,
        .dev_idx = 0,
        .kernarg_buf = .{ .va = 0, .size = 0, .handle = 0, .host_ptr = null, .kind = .host_pinned, .dev_idx = 0 },
        .kernarg_cap = 0,
    };
    defer {
        empty_graph.packets.deinit(std.testing.allocator);
        empty_graph.fallback_ops.deinit(std.testing.allocator);
    }
    try empty_graph.fallback_ops.append(std.testing.allocator, .{ .copy = .{ .dst_va = 0, .src_va = 0, .nbytes = 0 } });
    var strict_sink = try GraphCaptureSink.init(.strict_zero_eager, true);
    try std.testing.expectError(error.EagerDecodeForbidden, strict_sink.validateBeforeReplay(&empty_graph));
    try std.testing.expectError(error.EagerDecodeForbidden, strict_sink.markReplayed(&empty_graph, true));
    var allow_replay_sink = try GraphCaptureSink.init(.allow_eager_fallback, true);
    try allow_replay_sink.validateBeforeReplay(&empty_graph);
    _ = try allow_replay_sink.markReplayed(&empty_graph, true);

    const zero_pkt: RawAqlPacket = @splat(0);
    try empty_graph.packets.append(std.testing.allocator, zero_pkt);
    try strict_sink.validateBeforeReplay(&empty_graph);
    const replay_path = try strict_sink.markReplayed(&empty_graph, false);
    try std.testing.expect(replay_path.isZeroEager());
    try std.testing.expectEqual(DecodeDispatchMode.aql_graph_replay, replay_path.dispatchMode());
}

test "AqlGraph barrier-free chaining guards, parallel groups, and replay epochs" {
    const MockChainHal = struct {
        fn unimplDeinit(_: *anyopaque) void {}
        fn unimplInit(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return error.InvalidGpu;
        }
        fn allocMem(_: *anyopaque, _: u32, bytes: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
            const mem = std.testing.allocator.alignedAlloc(u8, .@"64", bytes) catch return error.OutOfMemory;
            @memset(mem, 0xAA);
            return .{
                .va = @intFromPtr(mem.ptr),
                .host_ptr = mem.ptr,
                .size = bytes,
                .handle = 1,
                .dev_idx = 0,
                .kind = .device_cached,
            };
        }
        fn freeMem(_: *anyopaque, buf: hal.GpuBuf) void {
            if (buf.host_ptr) |hp| {
                const slice: []align(64) u8 = @alignCast(hp[0..buf.size]);
                std.testing.allocator.free(slice);
            }
        }
        fn copyH2D(_: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
            const hp = buf.host_ptr orelse return error.OutOfMemory;
            @memcpy(hp[offset..][0..src.len], src);
        }
        fn unimplCopyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {
            return error.InvalidGpu;
        }
        fn unimplImport(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.InvalidGpu;
        }
        fn unimplPeer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            return error.InvalidGpu;
        }
        fn unimplLoad(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.InvalidGpu;
        }
        fn unimplGetK(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.InvalidGpu;
        }
        fn unimplCreateQ(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.InvalidGpu;
        }
        fn unimplDestroyQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplSubmit(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn unimplSubmitEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn unimplFlush(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn unimplWait(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn unimplPoll(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn unimplCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn unimplCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn unimplAllocSig(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.InvalidGpu;
        }
        fn unimplFreeSig(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 80;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 1030;
        }
        fn gpuInfo(_: *anyopaque, _: u32) hal.GpuInfo {
            return .{
                .dev_idx = 0,
                .gpu_id = 0,
                .drm_render_minor = 128,
                .simd_count = 80,
                .gfx_target = 1030,
                .simd_per_cu = 2,
                .max_waves_per_simd = 16,
            };
        }
        fn unimplBegin(_: *anyopaque, _: hal.QueueHandle, _: *AqlGraph) hal.Error!void {}
        fn unimplEnd(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn unimplReplay(_: *anyopaque, _: hal.QueueHandle, _: *const AqlGraph, _: ?*hal.Signal) hal.Error!void {}
    };

    var dummy: u8 = 0;
    const vt: hal.DeviceHAL.VTable = .{
        .deinit = MockChainHal.unimplDeinit,
        .initDevices = MockChainHal.unimplInit,
        .allocMem = MockChainHal.allocMem,
        .importDmabuf = MockChainHal.unimplImport,
        .freeMem = MockChainHal.freeMem,
        .enablePeerAccess = MockChainHal.unimplPeer,
        .loadHsaco = MockChainHal.unimplLoad,
        .getKernel = MockChainHal.unimplGetK,
        .createQueue = MockChainHal.unimplCreateQ,
        .destroyQueue = MockChainHal.unimplDestroyQ,
        .submitKernel = MockChainHal.unimplSubmit,
        .submitKernelEx = MockChainHal.unimplSubmitEx,
        .flushQueue = MockChainHal.unimplFlush,
        .submitBarrier = MockChainHal.unimplBarrier,
        .waitSignal = MockChainHal.unimplWait,
        .pollSignal = MockChainHal.unimplPoll,
        .submitCopyAsync = MockChainHal.unimplCopyAsync,
        .submitCopyBatchAsync = MockChainHal.unimplCopyBatchAsync,
        .copyH2D = MockChainHal.copyH2D,
        .copyD2H = MockChainHal.unimplCopyD2H,
        .allocSignal = MockChainHal.unimplAllocSig,
        .freeSignal = MockChainHal.unimplFreeSig,
        .simdCount = MockChainHal.simdCount,
        .gfxTarget = MockChainHal.gfxTarget,
        .gpuInfo = MockChainHal.gpuInfo,
        .beginGraphCapture = MockChainHal.unimplBegin,
        .endGraphCapture = MockChainHal.unimplEnd,
        .replayGraph = MockChainHal.unimplReplay,
    };
    const dev: hal.DeviceHAL = .{ .ctx = &dummy, .vtable = &vt };
    const gpu = MockChainHal.gpuInfo(&dummy, 0);

    const base_k: hal.KernelDesc = .{
        .module_idx = 0,
        .symbol_ptr = 1,
        .kernarg_size = 32,
        .group_segment_size = 0,
        .private_segment_size = 0,
        .hidden_offset = null,
        .vgpr_count = 64,
    };
    const chain_k: hal.KernelDesc = .{
        .module_idx = 0,
        .symbol_ptr = 2,
        .kernarg_size = 32 + @sizeOf(hal.AqlChainTicket),
        .group_segment_size = 0,
        .private_segment_size = 0,
        .hidden_offset = null,
        .vgpr_count = 64,
    };

    var g = try AqlGraph.init(std.testing.allocator, dev, 0, 4096);
    defer g.deinit();

    // 1. Disabled by default (HIX2_AQL_CHAIN=0): no counter alloc, preserves opts.barrier.
    const sel_off = g.selectChainStage(base_k, .{ .chain_kernel = chain_k, .m_tokens = 4 }, 32, .{ 32, 1, 1 }, .{ 128, 1, 1 }, 0);
    try std.testing.expect(!sel_off.use_chain);
    try std.testing.expect(g.chain_ctr_buf == null);
    try std.testing.expect(g.onUnchainedDispatch(true));
    try std.testing.expect(!g.onUnchainedDispatch(false));

    // 2. Enable chaining (HIX2_AQL_CHAIN=1): counter allocated and zero-initialized.
    try g.enableChain(gpu);
    try std.testing.expect(g.chain_enabled);
    try std.testing.expect(g.chain_ctr_buf != null);
    try std.testing.expectEqual(@as(u64, 0), std.mem.readInt(u64, g.chain_ctr_buf.?.host_ptr.?[0..8], .little));
    try std.testing.expectEqual(@as(u64, 4096 + 64), g.vramBytes());

    const cap = hal.maxResidentCtasForKernel(gpu, 128, 0, chain_k);
    try std.testing.expect(cap >= 160);

    // M > 64 and grid > cap fall back safely without clearing barrier.
    const sel_big_m = g.selectChainStage(base_k, .{ .chain_kernel = chain_k, .m_tokens = 65 }, 32, .{ 16, 1, 1 }, .{ 128, 1, 1 }, 0);
    try std.testing.expect(!sel_big_m.use_chain);
    const sel_over_cap = g.selectChainStage(base_k, .{ .chain_kernel = chain_k, .m_tokens = 4 }, 32, .{ cap + 1, 1, 1 }, .{ 128, 1, 1 }, 0);
    try std.testing.expect(!sel_over_cap.use_chain);

    // 3. Stage sequence: A(barrier=true,32) -> B(barrier=true,32) || C(barrier=false,16) -> D(barrier=true,16).
    const hp = g.kernarg_buf.host_ptr.?;
    const ka0: u32 = @intCast(try g.allocKernarg(64));
    const sel_a = g.selectChainStage(base_k, .{ .chain_kernel = chain_k, .m_tokens = 4 }, 32, .{ 32, 1, 1 }, .{ 128, 1, 1 }, 0);
    try std.testing.expect(sel_a.use_chain);
    const plan_a = try g.recordChainDispatch(sel_a, true, ka0);
    @memcpy(hp[ka0 + sel_a.ticket_rel_off ..][0..@sizeOf(hal.AqlChainTicket)], std.mem.asBytes(&plan_a.ticket));
    try std.testing.expect(plan_a.emit_aql_barrier); // window head keeps barrier

    const ka1: u32 = @intCast(try g.allocKernarg(64));
    const sel_b = g.selectChainStage(base_k, .{ .chain_kernel = chain_k, .m_tokens = 4 }, 32, .{ 32, 1, 1 }, .{ 128, 1, 1 }, 0);
    const plan_b = try g.recordChainDispatch(sel_b, true, ka1);
    @memcpy(hp[ka1 + sel_b.ticket_rel_off ..][0..@sizeOf(hal.AqlChainTicket)], std.mem.asBytes(&plan_b.ticket));
    try std.testing.expect(!plan_b.emit_aql_barrier); // AQL barrier cleared!
    try std.testing.expectEqual(hal.AQL_CHAIN_FLAG_WAIT, plan_b.ticket.flags);
    try std.testing.expectEqual(@as(u64, 32), plan_b.ticket.wait_target);
    // Retroactively patched FLAG_DONE onto A's ticket!
    const a_flags = std.mem.readInt(u32, hp[ka0 + sel_a.ticket_rel_off + @offsetOf(hal.AqlChainTicket, "flags") ..][0..4], .little);
    try std.testing.expectEqual(hal.AQL_CHAIN_FLAG_DONE, a_flags);

    // Parallel C (`opts.barrier=false`) shares B's wait_target=32 and joins pending_done.
    const ka2: u32 = @intCast(try g.allocKernarg(64));
    const sel_c = g.selectChainStage(base_k, .{ .chain_kernel = chain_k, .m_tokens = 4 }, 32, .{ 16, 1, 1 }, .{ 128, 1, 1 }, 0);
    const plan_c = try g.recordChainDispatch(sel_c, false, ka2);
    @memcpy(hp[ka2 + sel_c.ticket_rel_off ..][0..@sizeOf(hal.AqlChainTicket)], std.mem.asBytes(&plan_c.ticket));
    try std.testing.expect(!plan_c.emit_aql_barrier);
    try std.testing.expectEqual(@as(u64, 32), plan_c.ticket.wait_target);

    // D waits for A(32) + B(32) + C(16) = 80, setting FLAG_DONE on BOTH B and C.
    const ka3: u32 = @intCast(try g.allocKernarg(64));
    const sel_d = g.selectChainStage(base_k, .{ .chain_kernel = chain_k, .m_tokens = 4 }, 32, .{ 16, 1, 1 }, .{ 128, 1, 1 }, 0);
    const plan_d = try g.recordChainDispatch(sel_d, true, ka3);
    @memcpy(hp[ka3 + sel_d.ticket_rel_off ..][0..@sizeOf(hal.AqlChainTicket)], std.mem.asBytes(&plan_d.ticket));
    try std.testing.expect(!plan_d.emit_aql_barrier);
    try std.testing.expectEqual(@as(u64, 80), plan_d.ticket.wait_target);
    try std.testing.expectEqual(@as(u64, 80), g.chain_done_ctas);

    // 4. Window overflow splits safely with a hardware AQL barrier and drops D's DONE.
    const ka4: u32 = @intCast(try g.allocKernarg(64));
    const sel_e = g.selectChainStage(base_k, .{ .chain_kernel = chain_k, .m_tokens = 4 }, 32, .{ cap, 1, 1 }, .{ 128, 1, 1 }, 0);
    const plan_e = try g.recordChainDispatch(sel_e, false, ka4);
    try std.testing.expect(plan_e.emit_aql_barrier);
    try std.testing.expectEqual(@as(u64, 80), g.chain_done_ctas);

    // 5. Monotonic replay epoch patching: epoch 0 -> wait(32,32,80), epoch 1 -> wait(112,112,160).
    g.prepareChainReplay();
    try std.testing.expectEqual(@as(u64, 32), std.mem.readInt(u64, hp[ka1 + sel_b.ticket_rel_off + @offsetOf(hal.AqlChainTicket, "wait_target") ..][0..8], .little));
    try std.testing.expectEqual(@as(u64, 80), std.mem.readInt(u64, hp[ka3 + sel_d.ticket_rel_off + @offsetOf(hal.AqlChainTicket, "wait_target") ..][0..8], .little));
    g.prepareChainReplay();
    try std.testing.expectEqual(@as(u64, 112), std.mem.readInt(u64, hp[ka1 + sel_b.ticket_rel_off + @offsetOf(hal.AqlChainTicket, "wait_target") ..][0..8], .little));
    try std.testing.expectEqual(@as(u64, 112), std.mem.readInt(u64, hp[ka2 + sel_c.ticket_rel_off + @offsetOf(hal.AqlChainTicket, "wait_target") ..][0..8], .little));
    try std.testing.expectEqual(@as(u64, 160), std.mem.readInt(u64, hp[ka3 + sel_d.ticket_rel_off + @offsetOf(hal.AqlChainTicket, "wait_target") ..][0..8], .little));

    // Unchained dispatch after an open chained window forces hardware AQL barrier even if opts_barrier=false.
    try std.testing.expect(g.onUnchainedDispatch(false));
    try std.testing.expect(!g.onUnchainedDispatch(false));
}

test "AqlGraph propagates counter reset copyH2D failure on enableChain" {
    const State = struct {
        fail_h2d: bool = false,
    };
    const MockFailHal = struct {
        fn unimplDeinit(_: *anyopaque) void {}
        fn unimplInit(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return error.InvalidGpu;
        }
        fn allocMem(_: *anyopaque, _: u32, bytes: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
            const mem = std.testing.allocator.alignedAlloc(u8, .@"64", bytes) catch return error.OutOfMemory;
            @memset(mem, 0xAA);
            return .{ .va = @intFromPtr(mem.ptr), .host_ptr = mem.ptr, .size = bytes, .handle = 1, .dev_idx = 0, .kind = .device_cached };
        }
        fn freeMem(_: *anyopaque, buf: hal.GpuBuf) void {
            if (buf.host_ptr) |hp| {
                const slice: []align(64) u8 = @alignCast(hp[0..buf.size]);
                std.testing.allocator.free(slice);
            }
        }
        fn copyH2D(ctx: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
            const st: *State = @ptrCast(@alignCast(ctx));
            if (st.fail_h2d) return error.Timeout;
            const hp = buf.host_ptr orelse return error.OutOfMemory;
            @memcpy(hp[offset..][0..src.len], src);
        }
        fn unimplCopyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {
            return error.InvalidGpu;
        }
        fn unimplImport(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.InvalidGpu;
        }
        fn unimplPeer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            return error.InvalidGpu;
        }
        fn unimplLoad(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.InvalidGpu;
        }
        fn unimplGetK(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.InvalidGpu;
        }
        fn unimplCreateQ(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.InvalidGpu;
        }
        fn unimplDestroyQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplSubmit(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn unimplSubmitEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn unimplFlush(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn unimplWait(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn unimplPoll(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn unimplCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn unimplCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn unimplAllocSig(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.InvalidGpu;
        }
        fn unimplFreeSig(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 80;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 1030;
        }
        fn unimplBegin(_: *anyopaque, _: hal.QueueHandle, _: *AqlGraph) hal.Error!void {}
        fn unimplEnd(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn unimplReplay(_: *anyopaque, _: hal.QueueHandle, _: *const AqlGraph, _: ?*hal.Signal) hal.Error!void {}
    };

    var st = State{};
    const vt: hal.DeviceHAL.VTable = .{
        .deinit = MockFailHal.unimplDeinit,
        .initDevices = MockFailHal.unimplInit,
        .allocMem = MockFailHal.allocMem,
        .importDmabuf = MockFailHal.unimplImport,
        .freeMem = MockFailHal.freeMem,
        .enablePeerAccess = MockFailHal.unimplPeer,
        .loadHsaco = MockFailHal.unimplLoad,
        .getKernel = MockFailHal.unimplGetK,
        .createQueue = MockFailHal.unimplCreateQ,
        .destroyQueue = MockFailHal.unimplDestroyQ,
        .submitKernel = MockFailHal.unimplSubmit,
        .submitKernelEx = MockFailHal.unimplSubmitEx,
        .flushQueue = MockFailHal.unimplFlush,
        .submitBarrier = MockFailHal.unimplBarrier,
        .waitSignal = MockFailHal.unimplWait,
        .pollSignal = MockFailHal.unimplPoll,
        .submitCopyAsync = MockFailHal.unimplCopyAsync,
        .submitCopyBatchAsync = MockFailHal.unimplCopyBatchAsync,
        .copyH2D = MockFailHal.copyH2D,
        .copyD2H = MockFailHal.unimplCopyD2H,
        .allocSignal = MockFailHal.unimplAllocSig,
        .freeSignal = MockFailHal.unimplFreeSig,
        .simdCount = MockFailHal.simdCount,
        .gfxTarget = MockFailHal.gfxTarget,
        .beginGraphCapture = MockFailHal.unimplBegin,
        .endGraphCapture = MockFailHal.unimplEnd,
        .replayGraph = MockFailHal.unimplReplay,
    };
    const dev: hal.DeviceHAL = .{ .ctx = &st, .vtable = &vt };
    const gpu: hal.GpuInfo = .{
        .dev_idx = 0,
        .gpu_id = 0,
        .drm_render_minor = 128,
        .simd_count = 80,
        .gfx_target = 1030,
        .simd_per_cu = 2,
        .max_waves_per_simd = 16,
    };

    var g = try AqlGraph.init(std.testing.allocator, dev, 0, 4096);
    defer g.deinit();
    try g.enableChain(gpu);
    g.chain_replays = 1;
    // Simulate stale nonzero counter from GPU execution before reset failure.
    std.mem.writeInt(u64, g.chain_ctr_buf.?.host_ptr.?[0..8], 99, .little);

    st.fail_h2d = true;
    g.reset();
    try std.testing.expect(!g.chain_enabled);
    try std.testing.expect(g.chain_ctr_dirty);
    try std.testing.expectError(error.Timeout, g.enableChain(gpu));
    try std.testing.expect(!g.chain_enabled);

    // Once H2D recovers, enableChain zeroes the stale counter and succeeds.
    st.fail_h2d = false;
    try g.enableChain(gpu);
    try std.testing.expect(g.chain_enabled);
    try std.testing.expect(!g.chain_ctr_dirty);
    try std.testing.expectEqual(@as(u64, 0), std.mem.readInt(u64, g.chain_ctr_buf.?.host_ptr.?[0..8], .little));
}

test "applyPatchesToSliceWithContext patches tok_len_u32 and seq_len_u32 per seq" {
    var ka: [32]u8 = @splat(0);
    const patches = [_]PatchSlot{
        .{ .kernarg_off = 0, .seq_idx = 0, .kind = .pos_u32 },
        .{ .kernarg_off = 4, .seq_idx = 0, .kind = .tok_len_u32 },
        .{ .kernarg_off = 8, .seq_idx = 0, .kind = .seq_len_u32 },
        .{ .kernarg_off = 12, .seq_idx = 1, .kind = .tok_len_u32 },
        .{ .kernarg_off = 16, .seq_idx = 1, .kind = .seq_len_u32 },
    };
    const pos = [_]u32{ 100, 250 };
    const lens = [_]u32{ 4, 2 };
    applyPatchesToSliceWithContext(&ka, &patches, &.{}, .{
        .pos_per_seq = &pos,
        .tok_len_per_seq = &lens,
        .rand_per_seq = &.{},
    });
    try std.testing.expectEqual(@as(u32, 100), std.mem.readInt(u32, ka[0..4], .little));
    try std.testing.expectEqual(@as(u32, 4), std.mem.readInt(u32, ka[4..8], .little));
    try std.testing.expectEqual(@as(u32, 104), std.mem.readInt(u32, ka[8..12], .little));
    try std.testing.expectEqual(@as(u32, 2), std.mem.readInt(u32, ka[12..16], .little));
    try std.testing.expectEqual(@as(u32, 252), std.mem.readInt(u32, ka[16..20], .little));
}

test "applyPatchesToSliceWithContext patches PP seq, slot, stage VA, and flag VA dynamically" {
    var ka: [80]u8 = @splat(0);
    const patches = [_]PatchSlot{
        .{ .kernarg_off = 0, .seq_idx = 0, .kind = .pp_stage_va_u64 },
        .{ .kernarg_off = 8, .seq_idx = 1, .kind = .pp_stage_va_u64 },
        .{ .kernarg_off = 16, .seq_idx = 0, .kind = .pp_flag_va_u64 },
        .{ .kernarg_off = 24, .seq_idx = 1, .kind = .pp_flag_va_u64 },
        .{ .kernarg_off = 32, .seq_idx = 0, .kind = .pp_seq_u32 },
        .{ .kernarg_off = 36, .seq_idx = 0, .kind = .pp_slot_u32 },
    };
    applyPatchesToSliceWithContext(&ka, &patches, &.{}, .{
        .pp_seq = 7,
        .pp_slot = 1,
        .pp_in_stage_va = 0x1111_0000,
        .pp_out_stage_va = 0x2222_0000,
        .pp_in_flag_va = 0x3333_0040,
        .pp_out_flag_va = 0x4444_0040,
    });
    try std.testing.expectEqual(@as(u64, 0x1111_0000), std.mem.readInt(u64, ka[0..8], .little));
    try std.testing.expectEqual(@as(u64, 0x2222_0000), std.mem.readInt(u64, ka[8..16], .little));
    try std.testing.expectEqual(@as(u64, 0x3333_0040), std.mem.readInt(u64, ka[16..24], .little));
    try std.testing.expectEqual(@as(u64, 0x4444_0040), std.mem.readInt(u64, ka[24..32], .little));
    try std.testing.expectEqual(@as(u32, 7), std.mem.readInt(u32, ka[32..36], .little));
    try std.testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, ka[36..40], .little));
}

test "applyPatchesToSliceWithContext patches all five speculator PatchKind variants" {
    var ka: [64]u8 = @splat(0xAA);
    const patches = [_]PatchSlot{
        .{ .kernarg_off = 0, .seq_idx = 0, .kind = .spec_anchor_tok_u32 },
        .{ .kernarg_off = 8, .seq_idx = 0, .kind = .spec_seed_u64 },
        .{ .kernarg_off = 16, .seq_idx = 0, .kind = .spec_block_mask_va_u64 },
        .{ .kernarg_off = 24, .seq_idx = 1, .kind = .spec_active_k_u32 },
        .{ .kernarg_off = 28, .seq_idx = 1, .kind = .spec_bank_idx_u32 },
    };
    const anchors = [_]u32{4242};
    const seeds = [_]u64{0xDEAD_BEEF_CAFE_BABE};
    const ks = [_]u32{ 3, 5 };
    const banks = [_]u32{ 1, 2 };
    applyPatchesToSliceWithContext(&ka, &patches, &.{}, .{
        .spec_anchor_tok_per_seq = &anchors,
        .spec_seed_per_seq = &seeds,
        .spec_block_mask_va = 0x1000_2000_3000_4000,
        .spec_active_k_per_seq = &ks,
        .spec_bank_idx_per_seq = &banks,
    });
    try std.testing.expectEqual(@as(u32, 4242), std.mem.readInt(u32, ka[0..4], .little));
    try std.testing.expectEqual(@as(u64, 0xDEAD_BEEF_CAFE_BABE), std.mem.readInt(u64, ka[8..16], .little));
    try std.testing.expectEqual(@as(u64, 0x1000_2000_3000_4000), std.mem.readInt(u64, ka[16..24], .little));
    try std.testing.expectEqual(@as(u32, 5), std.mem.readInt(u32, ka[24..28], .little));
    try std.testing.expectEqual(@as(u32, 2), std.mem.readInt(u32, ka[28..32], .little));

    // Explicit null leaves fields untouched; explicit 0 clears block_mask_va to linear mode.
    applyPatchesToSliceWithContext(&ka, &patches, &.{}, .{
        .spec_block_mask_va = 0,
    });
    try std.testing.expectEqual(@as(u32, 4242), std.mem.readInt(u32, ka[0..4], .little));
    try std.testing.expectEqual(@as(u64, 0), std.mem.readInt(u64, ka[16..24], .little));
}

test "MPK step epilogue: normal advance, spec accept, active_k clamping, and kernarg patch" {
    var st: MpkStepState = .{
        .pos = 10,
        .active_k = 2,
        .max_k = 4,
        .max_seq_len = 20,
        .stop_token = 2,
        .last_token = 99,
        .accepted_tokens = 0, // treated as 1
        .target_active_k = 0, // keep active_k=2
        .cu_mask_full_residency = 1,
        .flags = MPK_STEP_FLAG_PATCH_KERNARGS,
    };
    var p_pos: u32 = 0xAAAA;
    var p_seq: u32 = 0xBBBB;
    var p_k: u32 = 0xCCCC;

    try std.testing.expectEqual(MpkStepStatus.ok, simulateMpkStepEpilogue(&st, &p_pos, &p_seq, &p_k));
    try std.testing.expectEqual(@as(u32, 11), st.pos);
    try std.testing.expectEqual(@as(u32, 2), st.active_k);
    try std.testing.expectEqual(@as(u32, 14), st.seq_len); // 11 + 1 + 2
    try std.testing.expectEqual(@as(u64, 1), st.complete_seq);
    try std.testing.expectEqual(@as(u32, 0), st.done_flag);
    try std.testing.expectEqual(@as(u32, 11), p_pos);
    try std.testing.expectEqual(@as(u32, 14), p_seq);
    try std.testing.expectEqual(@as(u32, 2), p_k);

    // Speculative accept of 6 tokens -> pos=17, remaining=3, so active_k clamped to 2 even though target=5 > max_k=4.
    st.accepted_tokens = 6;
    st.target_active_k = 5;
    st.flags = 0; // patch flag disabled -> patch slots must remain untouched
    try std.testing.expectEqual(MpkStepStatus.ok, simulateMpkStepEpilogue(&st, &p_pos, &p_seq, &p_k));
    try std.testing.expectEqual(@as(u32, 17), st.pos);
    try std.testing.expectEqual(@as(u32, 2), st.active_k);
    try std.testing.expectEqual(@as(u32, 20), st.seq_len);
    try std.testing.expectEqual(@as(u64, 2), st.complete_seq);
    try std.testing.expectEqual(@as(u32, 11), p_pos);

    // Explicit SET_ACTIVE_K=0 drops speculative depth to 0 without overwriting max_k.
    st.accepted_tokens = 1;
    st.target_active_k = 0;
    st.flags = MPK_STEP_FLAG_SET_ACTIVE_K;
    try std.testing.expectEqual(MpkStepStatus.ok, simulateMpkStepEpilogue(&st, &p_pos, &p_seq, &p_k));
    try std.testing.expectEqual(@as(u32, 18), st.pos);
    try std.testing.expectEqual(@as(u32, 0), st.active_k);
    try std.testing.expectEqual(@as(u32, 19), st.seq_len);
    try std.testing.expectEqual(@as(u64, 3), st.complete_seq);
}

test "MPK step epilogue: stop_token and max_seq_len termination + idempotence" {
    var eos_st: MpkStepState = .{
        .pos = 5,
        .active_k = 3,
        .max_k = 4,
        .max_seq_len = 64,
        .stop_token = 128009,
        .last_token = 128009,
        .accepted_tokens = 2,
        .cu_mask_full_residency = 1,
        .flags = MPK_STEP_FLAG_PATCH_KERNARGS,
    };
    var p_pos: u32 = 0;
    var p_seq: u32 = 0;
    var p_k: u32 = 99;
    try std.testing.expectEqual(MpkStepStatus.done_eos, simulateMpkStepEpilogue(&eos_st, &p_pos, &p_seq, &p_k));
    try std.testing.expectEqual(@as(u32, 7), eos_st.pos);
    try std.testing.expectEqual(@as(u32, 7), eos_st.seq_len);
    try std.testing.expectEqual(@as(u32, 0), eos_st.active_k);
    try std.testing.expectEqual(@as(u32, 1), eos_st.done_flag);
    try std.testing.expectEqual(@as(u64, 1), eos_st.complete_seq);
    try std.testing.expectEqual(@as(u32, 0), p_k);

    // Repeating after done_flag=1 is an idempotent no-op.
    try std.testing.expectEqual(MpkStepStatus.done_already, simulateMpkStepEpilogue(&eos_st, &p_pos, &p_seq, &p_k));
    try std.testing.expectEqual(@as(u32, 7), eos_st.pos);
    try std.testing.expectEqual(@as(u64, 1), eos_st.complete_seq);

    // max_seq_len clamps pos and sets done_max_len.
    var len_st: MpkStepState = .{
        .pos = 14,
        .active_k = 2,
        .max_k = 4,
        .max_seq_len = 16,
        .stop_token = MPK_NO_STOP_TOKEN,
        .last_token = MPK_NO_STOP_TOKEN, // disabled -> must not trigger EOS
        .accepted_tokens = 5,
        .cu_mask_full_residency = 1,
    };
    try std.testing.expectEqual(MpkStepStatus.done_max_len, simulateMpkStepEpilogue(&len_st, null, null, null));
    try std.testing.expectEqual(@as(u32, 16), len_st.pos);
    try std.testing.expectEqual(@as(u32, 16), len_st.seq_len);
    try std.testing.expectEqual(@as(u32, 0), len_st.active_k);
    try std.testing.expectEqual(@as(u32, 1), len_st.done_flag);
    try std.testing.expectEqual(@as(u64, 1), len_st.complete_seq);
}

test "MPK step epilogue: cu_mask_restricted bypass, wrap-free complete_seq, and residency gate" {
    var restricted: MpkStepState = .{
        .pos = 42,
        .seq_len = 45,
        .active_k = 2,
        .max_k = 4,
        .max_seq_len = 128,
        .accepted_tokens = 3,
        .cu_mask_full_residency = 0,
        .complete_seq = 9,
        .flags = MPK_STEP_FLAG_PATCH_KERNARGS,
    };
    var p_pos: u32 = 777;
    try std.testing.expectEqual(MpkStepStatus.bypassed_cu_mask, simulateMpkStepEpilogue(&restricted, &p_pos, null, null));
    try std.testing.expectEqual(@as(u32, 42), restricted.pos);
    try std.testing.expectEqual(@as(u32, 45), restricted.seq_len);
    try std.testing.expectEqual(@as(u32, 2), restricted.active_k);
    try std.testing.expectEqual(@as(u64, 9), restricted.complete_seq);
    try std.testing.expectEqual(@as(u32, 0), restricted.done_flag);
    try std.testing.expectEqual(@as(u32, 777), p_pos);

    // Wrap-free saturation at UINT64_MAX.
    var max_seq_st: MpkStepState = .{
        .pos = 1,
        .max_k = 4,
        .max_seq_len = 128,
        .cu_mask_full_residency = 1,
        .complete_seq = std.math.maxInt(u64),
    };
    try std.testing.expectEqual(MpkStepStatus.overflow, simulateMpkStepEpilogue(&max_seq_st, null, null, null));
    try std.testing.expectEqual(std.math.maxInt(u64), max_seq_st.complete_seq);
    try std.testing.expectEqual(@as(u32, 1), max_seq_st.pos);

    // Residency gate requires full CU mask and non-oversubscribed CTAs.
    try std.testing.expect(canUseMpkStepEpilogue(true, 72, 72, 144, 144));
    try std.testing.expect(!canUseMpkStepEpilogue(false, 72, 72, 144, 144));
    try std.testing.expect(!canUseMpkStepEpilogue(true, 36, 72, 144, 72));
    try std.testing.expect(!canUseMpkStepEpilogue(true, 72, 72, 144, 145));
    try std.testing.expect(!canUseMpkStepEpilogue(true, 72, 72, 144, 0));
    try std.testing.expect(!canUseMpkStepEpilogue(true, 0, 0, 144, 1));
}

test "AqlGraph.patchSlotVa and recordMpkStepEpilogue enforce residency gate and dispatch 1-wave system-release" {
    const MockEpilogueHal = struct {
        calls: u32 = 0,
        last_grid: [3]u32 = .{ 0, 0, 0 },
        last_block: [3]u32 = .{ 0, 0, 0 },
        last_state_va: u64 = 0,
        last_opts: hal.DispatchOpts = .{},

        fn allocMem(_: *anyopaque, _: u32, bytes: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
            const mem = std.testing.allocator.alignedAlloc(u8, .@"64", bytes) catch return error.OutOfMemory;
            @memset(mem, 0);
            return .{
                .va = @intFromPtr(mem.ptr),
                .host_ptr = mem.ptr,
                .size = bytes,
                .handle = 1,
                .dev_idx = 0,
                .kind = .device_cached,
            };
        }
        fn freeMem(_: *anyopaque, buf: hal.GpuBuf) void {
            if (buf.host_ptr) |hp| {
                const slice: []align(64) u8 = @alignCast(hp[0..buf.size]);
                std.testing.allocator.free(slice);
            }
        }
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {}
        fn importBuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.InvalidGpu;
        }
        fn peerVa(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            return error.InvalidGpu;
        }
        fn loadMod(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.InvalidGpu;
        }
        fn getK(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.InvalidGpu;
        }
        fn createQ(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.InvalidGpu;
        }
        fn destroyQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submit(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitEx(
            ctx: *anyopaque,
            _: hal.QueueHandle,
            _: hal.KernelDesc,
            grid: [3]u32,
            block: [3]u32,
            _: u32,
            ka: []const u8,
            _: ?*hal.Signal,
            opts: hal.DispatchOpts,
        ) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            self.last_grid = grid;
            self.last_block = block;
            self.last_state_va = std.mem.readInt(u64, ka[0..8], .little);
            self.last_opts = opts;
        }
        fn flush(_: *anyopaque, _: hal.QueueHandle) void {}
        fn barrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn wait(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn poll(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn copyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn copyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn allocSig(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.InvalidGpu;
        }
        fn freeSig(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn gpuInfo(_: *anyopaque, _: u32) hal.GpuInfo {
            return .{
                .dev_idx = 0,
                .gpu_id = 0,
                .drm_render_minor = 0,
                .simd_count = 144,
                .gfx_target = 100300,
            };
        }
        fn deinitMock(_: *anyopaque) void {}
        fn initDevicesMock(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return error.InvalidGpu;
        }
        fn begin(_: *anyopaque, _: hal.QueueHandle, _: *AqlGraph) hal.Error!void {}
        fn end(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replay(_: *anyopaque, _: hal.QueueHandle, _: *const AqlGraph, _: ?*hal.Signal) hal.Error!void {}
    };

    var mock: MockEpilogueHal = .{};
    const vt: hal.DeviceHAL.VTable = .{
        .deinit = MockEpilogueHal.deinitMock,
        .initDevices = MockEpilogueHal.initDevicesMock,
        .allocMem = MockEpilogueHal.allocMem,
        .importDmabuf = MockEpilogueHal.importBuf,
        .freeMem = MockEpilogueHal.freeMem,
        .enablePeerAccess = MockEpilogueHal.peerVa,
        .loadHsaco = MockEpilogueHal.loadMod,
        .getKernel = MockEpilogueHal.getK,
        .createQueue = MockEpilogueHal.createQ,
        .destroyQueue = MockEpilogueHal.destroyQ,
        .submitKernel = MockEpilogueHal.submit,
        .submitKernelEx = MockEpilogueHal.submitEx,
        .flushQueue = MockEpilogueHal.flush,
        .submitBarrier = MockEpilogueHal.barrier,
        .waitSignal = MockEpilogueHal.wait,
        .pollSignal = MockEpilogueHal.poll,
        .submitCopyAsync = MockEpilogueHal.copyAsync,
        .submitCopyBatchAsync = MockEpilogueHal.copyBatchAsync,
        .copyH2D = MockEpilogueHal.copyH2D,
        .copyD2H = MockEpilogueHal.copyD2H,
        .allocSignal = MockEpilogueHal.allocSig,
        .freeSignal = MockEpilogueHal.freeSig,
        .simdCount = MockEpilogueHal.simdCount,
        .gfxTarget = MockEpilogueHal.gfxTarget,
        .gpuInfo = MockEpilogueHal.gpuInfo,
        .beginGraphCapture = MockEpilogueHal.begin,
        .endGraphCapture = MockEpilogueHal.end,
        .replayGraph = MockEpilogueHal.replay,
    };
    const dev: hal.DeviceHAL = .{ .ctx = &mock, .vtable = &vt };

    var g = try AqlGraph.init(std.testing.allocator, dev, 0, 4096);
    defer g.deinit();
    g.kernarg_buf.va = 0x2000_0000;
    g.last_ka_off = 128;
    try g.recordPatch(0, 16, .pos_u32);
    try g.recordPatch(0, 20, .seq_len_u32);
    try g.recordPatch(0, 24, .spec_active_k_u32);

    try std.testing.expectEqual(@as(?u64, 0x2000_0000 + 144), g.patchSlotVa(0, .pos_u32));
    try std.testing.expectEqual(@as(?u64, 0x2000_0000 + 148), g.patchSlotVa(0, .seq_len_u32));
    try std.testing.expectEqual(@as(?u64, 0x2000_0000 + 152), g.patchSlotVa(0, .spec_active_k_u32));
    try std.testing.expectEqual(@as(?u64, null), g.patchSlotVa(1, .pos_u32));

    const fake_k: hal.KernelDesc = .{
        .module_idx = 0,
        .symbol_ptr = 7,
        .kernarg_size = @sizeOf(MpkStepEpilogueArgs),
        .group_segment_size = 0,
        .private_segment_size = 0,
        .hidden_offset = null,
    };
    const q: hal.QueueHandle = .{ .dev_idx = 0, .idx = 0 };
    try std.testing.expect(!try g.recordMpkStepEpilogue(q, fake_k, 0x3000_0000, false));
    try std.testing.expect(!try g.recordMpkStepEpilogue(q, fake_k, 0, true));
    try std.testing.expectEqual(@as(u32, 0), mock.calls);

    try std.testing.expect(try g.recordMpkStepEpilogue(q, fake_k, 0x3000_0000, true));
    try std.testing.expectEqual(@as(u32, 1), mock.calls);
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, mock.last_grid);
    try std.testing.expectEqual([3]u32{ 32, 1, 1 }, mock.last_block);
    try std.testing.expectEqual(@as(u64, 0x3000_0000), mock.last_state_va);
    try std.testing.expect(mock.last_opts.barrier);
    try std.testing.expectEqual(@as(?hal.FenceScope, .system), mock.last_opts.release);

    // Internal cross-queue signal tracking: dedup, ignore zero handle_va, and
    // re-arm all paired peer signals to 1 before ringing any doorbell.
    var g2 = try AqlGraph.init(std.testing.allocator, dev, 0, 4096);
    defer g2.deinit();
    var routes_val: i64 = 0;
    var gate_val: i64 = 0;
    var weights_val: i64 = 0;
    const routes_sig: hal.Signal = .{ .handle_va = 0x1000, .host_ptr = @ptrCast(@volatileCast(&routes_val)) };
    const gate_sig: hal.Signal = .{ .handle_va = 0x2000, .host_ptr = @ptrCast(@volatileCast(&gate_val)) };
    const weights_sig: hal.Signal = .{ .handle_va = 0x3000, .host_ptr = @ptrCast(@volatileCast(&weights_val)) };
    try g.recordInternalSignal(routes_sig);
    try g.recordInternalSignal(routes_sig);
    try g.recordInternalSignal(.{ .handle_va = 0, .host_ptr = null });
    try g2.recordInternalSignal(gate_sig);
    try g2.recordInternalSignal(weights_sig);
    try std.testing.expectEqual(@as(usize, 1), g.internal_signals.items.len);
    try std.testing.expectEqual(@as(usize, 2), g2.internal_signals.items.len);
    AqlGraph.resetInternalSignalsMany(&.{ &g, &g2 });
    try std.testing.expectEqual(@as(i64, 1), routes_val);
    try std.testing.expectEqual(@as(i64, 1), gate_val);
    try std.testing.expectEqual(@as(i64, 1), weights_val);
    g.reset();
    try std.testing.expectEqual(@as(usize, 0), g.internal_signals.items.len);

    // Dynamic kernarg auto-grow across >= 2 doublings preserves bytes, rebases
    // dispatch packet kernarg_address [40..48], leaves barriers untouched, and
    // keeps PatchSlot / BankVaPatch offsets valid.
    var ga = try AqlGraph.init(std.testing.allocator, dev, 0, 4096);
    defer ga.deinit();
    const initial_cap = ga.kernarg_cap;
    const initial_va = ga.kernarg_buf.va;
    const off0 = try ga.allocKernarg(2048);
    ga.last_ka_off = @intCast(off0);
    const sentinel = [_]u8{ 0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x23, 0x45, 0x67 };
    @memcpy(ga.kernarg_buf.host_ptr.?[off0..][0..sentinel.len], &sentinel);
    try ga.recordPatch(0, 0, .pos_u32);
    try ga.recordBankVaPatch(16, 2, 2, .{ 0x100, 0x200, 0, 0, 0, 0, 0, 0 });

    var dispatch_pkt: RawAqlPacket = @splat(0);
    dispatch_pkt[0] = 2; // HSA_PACKET_TYPE_KERNEL_DISPATCH
    std.mem.writeInt(u64, dispatch_pkt[40..48], initial_va + off0, .little);
    try ga.packets.append(std.testing.allocator, dispatch_pkt);

    var barrier_pkt: RawAqlPacket = @splat(0);
    barrier_pkt[0] = 3; // HSA_PACKET_TYPE_BARRIER_AND
    const barrier_payload: u64 = initial_va + off0;
    std.mem.writeInt(u64, barrier_pkt[40..48], barrier_payload, .little);
    try ga.packets.append(std.testing.allocator, barrier_pkt);

    // First doubling (4096 -> 8192).
    const off1 = try ga.allocKernarg(4096);
    try std.testing.expectEqual(@as(usize, 2048), off1);
    try std.testing.expect(ga.kernarg_cap >= initial_cap * 2);
    // Second doubling (8192 -> 16384+).
    const off2 = try ga.allocKernarg(8192);
    try std.testing.expectEqual(@as(usize, 6144), off2);
    try std.testing.expect(ga.kernarg_cap >= initial_cap * 4);
    // Prior kernarg bytes copied verbatim.
    try std.testing.expectEqualSlices(u8, &sentinel, ga.kernarg_buf.host_ptr.?[off0..][0..sentinel.len]);
    // Dispatch packet kernarg_address rebased; barrier packet untouched.
    try std.testing.expectEqual(
        ga.kernarg_buf.va + off0,
        std.mem.readInt(u64, ga.packets.items[0][40..48], .little),
    );
    try std.testing.expectEqual(
        barrier_payload,
        std.mem.readInt(u64, ga.packets.items[1][40..48], .little),
    );
    // Offset-based patch tables remain valid against the grown arena.
    try std.testing.expectEqual(@as(?u64, ga.kernarg_buf.va + off0), ga.patchSlotVa(0, .pos_u32));
    try std.testing.expectEqual(@as(u32, @intCast(off0 + 16)), ga.bank_va_patches.items[0].kernarg_off);
}
