//! DeepSeek-V4.1-Flash (`HI2 v6.2` and native `MXFP4`/`MXFP8` safetensors, read-only) GPU weight loader.
//!
//! Allocates one `VramArena` per transformer layer (`MTLResourceStorageModeShared` on Metal)
//! plus one globals arena (`embed`, `head`, `norm`). When a native `MXFP4`/`MXFP8` checkpoint
//! exceeds the device working-set budget, upper MoE layers use a bounded NVMe `F_NOCACHE` LRU
//! expert pool (`MxfpNvmeExpertPool`) with zero disk writes into the source checkpoint directory.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const st_dir_mod = @import("../../loader/safetensors_dir.zig");
const st = @import("../../loader/safetensors.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const model_config = @import("../../loader/model_config.zig");
const spec = @import("../../spec/spec.zig");
const tokenizer_mod = @import("../../loader/tokenizer.zig");
const ds41_cfg = @import("config.zig");
const engram_mod = @import("engram.zig");
const mtp_mod = @import("mtp.zig");

const SafetensorsDir = st_dir_mod.SafetensorsDir;
const VramArena = arena_mod.VramArena;

pub const EngramLayerWeights = struct {
    slot: usize,
    embed_head_dim: u32,
    wkv: mtp_mod.Mxfp8MatrixGpu,
    qk_weight_va: u64, // float[hc_count, hidden] = f32(q_weight) * f32(k_weight)
};

pub const LoadOptions = struct {
    allow_no_engram: bool = false,
    tokenizer_path: ?[]const u8 = null,
    speculator_mode: spec.SpeculatorMode = .auto,
    moe_offload_pct: ?u8 = null,
    moe_pool_slots: ?u32 = null,
    kv_reserve_bytes: usize = 16 * 1024 * 1024 * 1024,
};

pub const DenseFloatMatrixGpu = struct {
    va: u64,
    n_rows: u32,
    k_cols: u32,
    is_bf16: bool,
    fp16_range_safe: bool = true,
};

fn bf16BytesFitFp16(bytes: []const u8) bool {
    var i: usize = 0;
    while (i + 1 < bytes.len) : (i += 2) {
        const bits = std.mem.readInt(u16, bytes[i..][0..2], .little);
        const mag = bits & 0x7fff;
        // Reject BF16 magnitudes that overflow FP16 (> 65504 / Inf / NaN: mag > 0x477f)
        // or underflow below FP16's smallest nonzero representable subnormal (2^-24: mag < 0x3380).
        if (mag > 0x477f or (mag != 0 and mag < 0x3380)) return false;
    }
    return true;
}

fn sliceDenseWoAGroup(m: DenseFloatMatrixGpu, g: usize, o_rank: u32, o_grp_in: u32) MatrixGpu {
    const row_bytes: u64 = @as(u64, o_rank) * o_grp_in * 2;
    return .{ .dense = .{
        .va = m.va + g * row_bytes,
        .n_rows = o_rank,
        .k_cols = o_grp_in,
        .is_bf16 = m.is_bf16,
        .fp16_range_safe = m.fp16_range_safe,
    } };
}

pub const MatrixGpu = union(enum) {
    hi2_v6: Hi2MatrixGpu,
    mxfp8: mtp_mod.Mxfp8MatrixGpu,
    mxfp4: mtp_mod.Mxfp8MatrixGpu,
    dense: DenseFloatMatrixGpu,

    pub fn rows(self: MatrixGpu) u32 {
        return switch (self) {
            .hi2_v6 => |m| m.desc.r_total,
            .mxfp8, .mxfp4 => |m| m.n_rows,
            .dense => |m| m.n_rows,
        };
    }

    pub fn cols(self: MatrixGpu) u32 {
        return switch (self) {
            .hi2_v6 => |m| m.desc.k_cols,
            .mxfp8, .mxfp4 => |m| m.k_cols,
            .dense => |m| m.k_cols,
        };
    }
};

pub const Hi2MatrixGpu = struct {
    desc: abi.Hix2Hi2V6Desc,
    desc_va: u64,
    blob_bytes: usize,
};

pub const MhcGpu = struct {
    fn_va: u64,   // float[24, 4*H]
    base_va: u64, // float[24]
    scale_va: u64,// float[3]
};

pub const CompressorGpu = struct {
    wkv: MatrixGpu,
    wgate: ?MatrixGpu = null,
    norm_va: u64,
    norm_is_bf16: bool,
};

pub const IndexerGpu = struct {
    wq_b: MatrixGpu,
    weights_proj: MatrixGpu,
    wk: ?MatrixGpu = null,
    k_norm_va: u64 = 0,
    k_norm_is_bf16: bool = true,
};

pub const LayerWeights = struct {
    arena: VramArena,
    hc_attn: MhcGpu,
    hc_ffn: MhcGpu,
    attn_norm_va: u64,
    attn_norm_is_bf16: bool,
    wq_a: MatrixGpu,
    q_norm_va: u64,
    q_norm_is_bf16: bool,
    wq_b: MatrixGpu,
    wkv: MatrixGpu,
    kv_norm_va: u64,
    kv_norm_is_bf16: bool,
    wo_a_groups: []MatrixGpu, // o_groups slices of [o_lora_rank, group_in]
    wo_a_descs_va: u64, // Hix2Hi2V6Desc[o_groups] (HI2 v6 only)
    wo_b: MatrixGpu,
    attn_sink_va: u64, // float[num_attention_heads]
    compressor: ?CompressorGpu = null,
    indexer: ?IndexerGpu = null,

    ffn_norm_va: u64,
    ffn_norm_is_bf16: bool,
    gate_w_va: u64,
    gate_w_is_bf16: bool,
    gate_bias_va: u64,
    shared_w1: MatrixGpu,
    shared_w3: MatrixGpu,
    shared_w13_descs_va: u64, // Hix2Hi2V6Desc[2] (HI2 v6 only)
    shared_w2: MatrixGpu,
    w1_descs_va: u64, // Hix2Hi2V6Desc[n_routed_experts] (HI2 v6 only)
    w3_descs_va: u64,
    w2_descs_va: u64,
    moe_has_blk_scales: bool = false,
    moe_has_cb3: bool = false,
    moe_all_soa_shfl: bool = false,
    shared_w13_has_cb3: bool = false,
    moe_is_mxfp: bool = false,
    moe_is_mxfp4: bool = true,
    moe_resident: bool = true,
    moe_pool_layer_idx: u32 = 0,
    experts_w1_q_va: u64 = 0,
    experts_w1_sc_va: u64 = 0,
    experts_w3_q_va: u64 = 0,
    experts_w3_sc_va: u64 = 0,
    experts_w2_q_va: u64 = 0,
    experts_w2_sc_va: u64 = 0,
    w13_weight_stride: u32 = 0,
    w13_scales_stride: u32 = 0,
    w2_weight_stride: u32 = 0,
    w2_scales_stride: u32 = 0,
    compress_ratio: u32,
    kv_source_slot: ?usize,
    index_source_slot: ?usize,
    is_kv_source: bool,
    is_index_source: bool,
    engram: ?EngramLayerWeights = null,
};

pub const MxfpNvmeExpertPool = struct {
    pub const TensorSliceLoc = struct {
        fd_idx: u32 = 0,
        offset: u64 = 0,
    };
    pub const ExpertLoc = struct {
        w1_q: TensorSliceLoc = .{},
        w1_sc: TensorSliceLoc = .{},
        w3_q: TensorSliceLoc = .{},
        w3_sc: TensorSliceLoc = .{},
        w2_q: TensorSliceLoc = .{},
        w2_sc: TensorSliceLoc = .{},
    };
    pub const SlotEntry = struct {
        layer_idx: u32 = std.math.maxInt(u32),
        eid: u32 = 0,
        ref_bit: bool = false,
        pinned_gen: u64 = 0,
    };
    const FetchJob = struct {
        slot: u32,
        loc: ExpertLoc,
    };

    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: VramArena,
    pool_slots: u32,
    n_offloaded_layers: u32,
    n_experts: u32,
    w13_q_bytes: usize,
    w13_sc_bytes: usize,
    w2_q_bytes: usize,
    w2_sc_bytes: usize,
    w1_q_s: arena_mod.VramSlice,
    w1_sc_s: arena_mod.VramSlice,
    w3_q_s: arena_mod.VramSlice,
    w3_sc_s: arena_mod.VramSlice,
    w2_q_s: arena_mod.VramSlice,
    w2_sc_s: arena_mod.VramSlice,
    w13_weight_stride: u32,
    w13_scales_stride: u32,
    w2_weight_stride: u32,
    w2_scales_stride: u32,

    fd_map: std.StringHashMap(u32),
    fds: std.ArrayList(st.Fd),
    locs: []ExpertLoc,
    entries: []SlotEntry,
    key_to_slot: std.AutoHashMap(u64, u32),
    clock_hand: usize = 0,
    gen: u64 = 1,
    hits: u64 = 0,
    misses: u64 = 0,
    bytes_read: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        n_offloaded_layers: u32,
        n_experts: u32,
        inter_dim: u32,
        hidden_dim: u32,
        is_mxfp4: bool,
        pool_slots: u32,
    ) !MxfpNvmeExpertPool {
        if (pool_slots == 0 or n_offloaded_layers == 0 or n_experts == 0) return error.InvalidArgs;
        const w13_q_bytes: usize = if (is_mxfp4) @as(usize, inter_dim) * (hidden_dim / 2) else @as(usize, inter_dim) * hidden_dim;
        const w13_sc_bytes: usize = @as(usize, inter_dim) * (hidden_dim / 32);
        const w2_q_bytes: usize = if (is_mxfp4) @as(usize, hidden_dim) * (inter_dim / 2) else @as(usize, hidden_dim) * inter_dim;
        const w2_sc_bytes: usize = @as(usize, hidden_dim) * (inter_dim / 32);
        const slots_usize: usize = pool_slots;
        const total_bytes = slots_usize * (w13_q_bytes * 2 + w13_sc_bytes * 2 + w2_q_bytes + w2_sc_bytes) + 64 * 1024;

        var arena = try VramArena.init(device, 0, total_bytes, mem_kind);
        errdefer arena.deinit(device);

        const w1_q_s = try arena.alloc(slots_usize * w13_q_bytes, 256);
        const w1_sc_s = try arena.alloc(slots_usize * w13_sc_bytes, 256);
        const w3_q_s = try arena.alloc(slots_usize * w13_q_bytes, 256);
        const w3_sc_s = try arena.alloc(slots_usize * w13_sc_bytes, 256);
        const w2_q_s = try arena.alloc(slots_usize * w2_q_bytes, 256);
        const w2_sc_s = try arena.alloc(slots_usize * w2_sc_bytes, 256);

        const locs = try allocator.alloc(ExpertLoc, @as(usize, n_offloaded_layers) * n_experts);
        errdefer allocator.free(locs);
        @memset(locs, .{});

        const entries = try allocator.alloc(SlotEntry, slots_usize);
        errdefer allocator.free(entries);
        @memset(entries, .{});

        var key_to_slot = std.AutoHashMap(u64, u32).init(allocator);
        errdefer key_to_slot.deinit();
        try key_to_slot.ensureTotalCapacity(pool_slots);

        return .{
            .allocator = allocator,
            .device = device,
            .arena = arena,
            .pool_slots = pool_slots,
            .n_offloaded_layers = n_offloaded_layers,
            .n_experts = n_experts,
            .w13_q_bytes = w13_q_bytes,
            .w13_sc_bytes = w13_sc_bytes,
            .w2_q_bytes = w2_q_bytes,
            .w2_sc_bytes = w2_sc_bytes,
            .w1_q_s = w1_q_s,
            .w1_sc_s = w1_sc_s,
            .w3_q_s = w3_q_s,
            .w3_sc_s = w3_sc_s,
            .w2_q_s = w2_q_s,
            .w2_sc_s = w2_sc_s,
            .w13_weight_stride = @intCast(w13_q_bytes / 4),
            .w13_scales_stride = @intCast(w13_sc_bytes),
            .w2_weight_stride = @intCast(w2_q_bytes / 4),
            .w2_scales_stride = @intCast(w2_sc_bytes),
            .fd_map = std.StringHashMap(u32).init(allocator),
            .fds = .empty,
            .locs = locs,
            .entries = entries,
            .key_to_slot = key_to_slot,
        };
    }

    pub fn deinit(self: *MxfpNvmeExpertPool) void {
        self.key_to_slot.deinit();
        self.allocator.free(self.entries);
        self.allocator.free(self.locs);
        for (self.fds.items) |fd| engram_mod.closeNvmeFd(fd);
        self.fds.deinit(self.allocator);
        var it = self.fd_map.keyIterator();
        while (it.next()) |kp| self.allocator.free(kp.*);
        self.fd_map.deinit();
        self.arena.deinit(self.device);
    }

    fn getOrOpenFdIdx(self: *MxfpNvmeExpertPool, shard_path: []const u8) !u32 {
        if (self.fd_map.get(shard_path)) |idx| return idx;
        const fd = try engram_mod.openNvmeFd(shard_path, true);
        errdefer engram_mod.closeNvmeFd(fd);
        const dup = try self.allocator.dupe(u8, shard_path);
        errdefer self.allocator.free(dup);
        const idx: u32 = @intCast(self.fds.items.len);
        try self.fds.append(self.allocator, fd);
        try self.fd_map.put(dup, idx);
        return idx;
    }

    pub fn registerExpertLoc(
        self: *MxfpNvmeExpertPool,
        pool_layer_idx: u32,
        eid: u32,
        w1_q: *const SafetensorsDir.TensorLocation,
        w1_sc: *const SafetensorsDir.TensorLocation,
        w3_q: *const SafetensorsDir.TensorLocation,
        w3_sc: *const SafetensorsDir.TensorLocation,
        w2_q: *const SafetensorsDir.TensorLocation,
        w2_sc: *const SafetensorsDir.TensorLocation,
    ) !void {
        if (w1_q.byte_len != self.w13_q_bytes or w1_sc.byte_len != self.w13_sc_bytes or
            w3_q.byte_len != self.w13_q_bytes or w3_sc.byte_len != self.w13_sc_bytes or
            w2_q.byte_len != self.w2_q_bytes or w2_sc.byte_len != self.w2_sc_bytes)
        {
            return error.InvalidWeightShape;
        }
        const idx = @as(usize, pool_layer_idx) * self.n_experts + eid;
        self.locs[idx] = .{
            .w1_q = .{ .fd_idx = try self.getOrOpenFdIdx(w1_q.shard_path), .offset = w1_q.file_offset },
            .w1_sc = .{ .fd_idx = try self.getOrOpenFdIdx(w1_sc.shard_path), .offset = w1_sc.file_offset },
            .w3_q = .{ .fd_idx = try self.getOrOpenFdIdx(w3_q.shard_path), .offset = w3_q.file_offset },
            .w3_sc = .{ .fd_idx = try self.getOrOpenFdIdx(w3_sc.shard_path), .offset = w3_sc.file_offset },
            .w2_q = .{ .fd_idx = try self.getOrOpenFdIdx(w2_q.shard_path), .offset = w2_q.file_offset },
            .w2_sc = .{ .fd_idx = try self.getOrOpenFdIdx(w2_sc.shard_path), .offset = w2_sc.file_offset },
        };
    }

    fn keyFor(layer_idx: u32, eid: u32) u64 {
        return (@as(u64, layer_idx) << 32) | eid;
    }

    fn allocVictimSlot(self: *MxfpNvmeExpertPool) !u32 {
        var scanned: usize = 0;
        const limit = self.entries.len * 2 + 4;
        while (scanned < limit) : (scanned += 1) {
            const s = self.clock_hand;
            self.clock_hand = (self.clock_hand + 1) % self.entries.len;
            const e = &self.entries[s];
            if (e.pinned_gen == self.gen) continue;
            if (e.ref_bit) {
                e.ref_bit = false;
                continue;
            }
            if (e.layer_idx != std.math.maxInt(u32)) {
                _ = self.key_to_slot.remove(keyFor(e.layer_idx, e.eid));
            }
            return @intCast(s);
        }
        return error.ExpertPoolExhausted;
    }

    fn loadJobSlices(self: *MxfpNvmeExpertPool, job: FetchJob, bounce_opt: ?[]u8) !void {
        const s: usize = job.slot;
        const pieces = [6]struct { slice: arena_mod.VramSlice, len: usize, loc: TensorSliceLoc }{
            .{ .slice = self.w1_q_s, .len = self.w13_q_bytes, .loc = job.loc.w1_q },
            .{ .slice = self.w1_sc_s, .len = self.w13_sc_bytes, .loc = job.loc.w1_sc },
            .{ .slice = self.w3_q_s, .len = self.w13_q_bytes, .loc = job.loc.w3_q },
            .{ .slice = self.w3_sc_s, .len = self.w13_sc_bytes, .loc = job.loc.w3_sc },
            .{ .slice = self.w2_q_s, .len = self.w2_q_bytes, .loc = job.loc.w2_q },
            .{ .slice = self.w2_sc_s, .len = self.w2_sc_bytes, .loc = job.loc.w2_sc },
        };
        const fd_items = self.fds.items;
        if (self.arena.buf.host_ptr) |hp| {
            for (pieces) |p| {
                const off = p.slice.offset + s * p.len;
                try engram_mod.preadExact(fd_items[p.loc.fd_idx], hp[off .. off + p.len], p.loc.offset);
            }
        } else {
            const b = bounce_opt.?;
            for (pieces) |p| {
                const dst = b[0..p.len];
                try engram_mod.preadExact(fd_items[p.loc.fd_idx], dst, p.loc.offset);
                try self.arena.copyIn(self.device, .{ .va = p.slice.va + s * p.len, .offset = p.slice.offset + s * p.len, .size = p.len }, dst);
            }
        }
    }

    const WorkerCtx = struct {
        pool: *MxfpNvmeExpertPool,
        jobs: []const FetchJob,
        next_idx: std.atomic.Value(usize),
        err: ?anyerror = null,
        err_lock: std.atomic.Mutex = .unlocked,

        fn run(ctx: *WorkerCtx) void {
            while (true) {
                const ji = ctx.next_idx.fetchAdd(1, .monotonic);
                if (ji >= ctx.jobs.len) break;
                ctx.pool.loadJobSlices(ctx.jobs[ji], null) catch |e| {
                    while (!ctx.err_lock.tryLock()) {}
                    if (ctx.err == null) ctx.err = e;
                    ctx.err_lock.unlock();
                    return;
                };
            }
        }
    };

    pub fn prepareBatchSlotMap(
        self: *MxfpNvmeExpertPool,
        pool_layer_idx: u32,
        raw_eids: []const i32,
        eid_map_out: []i32,
    ) !void {
        if (eid_map_out.len < self.n_experts) return error.LengthMismatch;
        self.gen += 1;
        const eid_to_slot = eid_map_out[0..self.n_experts];
        @memset(eid_to_slot, -1);

        var stack_miss: [512]u32 = undefined;
        var miss_heap: std.ArrayList(u32) = .empty;
        defer miss_heap.deinit(self.allocator);
        var miss_count: usize = 0;

        for (raw_eids) |raw_eid| {
            const eid: u32 = @intCast(@mod(raw_eid, @as(i32, @intCast(self.n_experts))));
            if (eid_to_slot[eid] != -1) continue;
            if (self.key_to_slot.get(keyFor(pool_layer_idx, eid))) |slot| {
                self.entries[slot].ref_bit = true;
                self.entries[slot].pinned_gen = self.gen;
                eid_to_slot[eid] = @intCast(slot);
                self.hits += 1;
            } else {
                eid_to_slot[eid] = -2;
                if (miss_count < stack_miss.len) {
                    stack_miss[miss_count] = eid;
                } else {
                    if (miss_count == stack_miss.len) {
                        try miss_heap.appendSlice(self.allocator, stack_miss[0..]);
                    }
                    try miss_heap.append(self.allocator, eid);
                }
                miss_count += 1;
            }
        }

        const missing_eids: []const u32 = if (miss_count <= stack_miss.len) stack_miss[0..miss_count] else miss_heap.items;
        if (missing_eids.len > 0) {
            const jobs = try self.allocator.alloc(FetchJob, missing_eids.len);
            defer self.allocator.free(jobs);
            const PendingEntry = struct { eid: u32, slot: u32 };
            const pending = try self.allocator.alloc(PendingEntry, missing_eids.len);
            defer self.allocator.free(pending);
            var allocated_n: usize = 0;
            var committed = false;
            errdefer if (!committed) {
                for (pending[0..allocated_n]) |p| {
                    self.entries[p.slot] = .{};
                }
            };
            const loc_base = @as(usize, pool_layer_idx) * self.n_experts;
            for (missing_eids, 0..) |eid, ji| {
                const slot = try self.allocVictimSlot();
                // Pin and reserve slot while loading slices without publishing to key_to_slot yet.
                self.entries[slot] = .{
                    .layer_idx = std.math.maxInt(u32),
                    .eid = 0,
                    .ref_bit = false,
                    .pinned_gen = self.gen,
                };
                pending[ji] = .{ .eid = eid, .slot = slot };
                allocated_n = ji + 1;
                eid_to_slot[eid] = @intCast(slot);
                jobs[ji] = .{ .slot = slot, .loc = self.locs[loc_base + eid] };
            }

            if (self.arena.buf.host_ptr != null and jobs.len >= 4) {
                const n_workers: usize = @min(jobs.len, 8);
                var ctx = WorkerCtx{
                    .pool = self,
                    .jobs = jobs,
                    .next_idx = std.atomic.Value(usize).init(0),
                };
                var threads: [8]?std.Thread = @splat(null);
                for (0..n_workers) |wi| {
                    threads[wi] = std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx}) catch null;
                    if (threads[wi] == null) break;
                }
                var any_spawned = false;
                for (threads[0..n_workers]) |t_opt| {
                    if (t_opt) |_| {
                        any_spawned = true;
                    }
                }
                if (!any_spawned) {
                    WorkerCtx.run(&ctx);
                } else {
                    for (threads[0..n_workers]) |t_opt| {
                        if (t_opt) |t| t.join();
                    }
                }
                if (ctx.err) |e| return e;
            } else {
                const max_piece = @max(self.w13_q_bytes, self.w2_q_bytes);
                const bounce: ?[]u8 = if (self.arena.buf.host_ptr == null) try self.allocator.alloc(u8, max_piece) else null;
                defer if (bounce) |b| self.allocator.free(b);
                for (jobs) |job| try self.loadJobSlices(job, bounce);
            }
            try self.key_to_slot.ensureUnusedCapacity(@intCast(pending.len));
            for (pending) |p| {
                self.key_to_slot.putAssumeCapacity(keyFor(pool_layer_idx, p.eid), p.slot);
                self.entries[p.slot] = .{
                    .layer_idx = pool_layer_idx,
                    .eid = p.eid,
                    .ref_bit = true,
                    .pinned_gen = self.gen,
                };
            }
            committed = true;
            const per_exp = self.w13_q_bytes * 2 + self.w13_sc_bytes * 2 + self.w2_q_bytes + self.w2_sc_bytes;
            self.misses += jobs.len;
            self.bytes_read += jobs.len * per_exp;
        }
    }

    pub fn prepareBatchSlots(
        self: *MxfpNvmeExpertPool,
        pool_layer_idx: u32,
        raw_eids: []const i32,
        mapped_eids: []i32,
    ) !void {
        if (raw_eids.len != mapped_eids.len) return error.LengthMismatch;
        var stack_map: [1024]i32 = undefined;
        const heap_map: ?[]i32 = if (self.n_experts > stack_map.len)
            try self.allocator.alloc(i32, self.n_experts)
        else
            null;
        defer if (heap_map) |hm| self.allocator.free(hm);
        const eid_to_slot: []i32 = if (heap_map) |hm| hm else stack_map[0..self.n_experts];
        try self.prepareBatchSlotMap(pool_layer_idx, raw_eids, eid_to_slot);

        for (raw_eids, mapped_eids) |raw_eid, *dst| {
            const eid: u32 = @intCast(@mod(raw_eid, @as(i32, @intCast(self.n_experts))));
            dst.* = eid_to_slot[eid];
        }
    }
};

pub const DeepSeek41Weights = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    mc: model_config.ModelConfig,
    globals_arena: VramArena,
    embed_va: u64,
    embed_is_bf16: bool,
    head_va: u64,
    head_is_bf16: bool,
    norm_va: u64,
    norm_is_bf16: bool,
    layers: []LayerWeights,
    moe_pool: ?*MxfpNvmeExpertPool = null,
    has_offloaded_moe: bool = false,
    engram: ?engram_mod.EngramRuntimeData = null,
    mtp: ?mtp_mod.MtpWeights = null,
    total_vram_bytes: u64,

    pub fn deinit(self: *DeepSeek41Weights) void {
        if (self.mtp) |*m| m.deinit();
        if (self.engram) |*e| e.deinit();
        if (self.moe_pool) |p| {
            p.deinit();
            self.allocator.destroy(p);
        }
        for (self.layers) |*lay| {
            self.allocator.free(lay.wo_a_groups);
            lay.arena.deinit(self.device);
        }
        self.allocator.free(self.layers);
        self.globals_arena.deinit(self.device);
    }
};

fn uploadDenseConvertedF32(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    res: SafetensorsDir.LookupResult,
) !u64 {
    const n = res.meta.numel();
    switch (res.meta.dtype) {
        .f32 => {
            const s = try arena.allocUpload(device, res.bytes, 256);
            return s.va;
        },
        .f16 => {
            const tmp = try allocator.alloc(f32, n);
            defer allocator.free(tmp);
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, res.bytes[i * 2 ..][0..2], .little);
                tmp[i] = @floatCast(@as(f16, @bitCast(bits)));
            }
            const s = try arena.allocUpload(device, std.mem.sliceAsBytes(tmp), 256);
            return s.va;
        },
        .bf16 => {
            const tmp = try allocator.alloc(f32, n);
            defer allocator.free(tmp);
            for (0..n) |i| {
                const bits: u32 = @as(u32, std.mem.readInt(u16, res.bytes[i * 2 ..][0..2], .little)) << 16;
                tmp[i] = @bitCast(bits);
            }
            const s = try arena.allocUpload(device, std.mem.sliceAsBytes(tmp), 256);
            return s.va;
        },
        else => return error.UnsupportedDType,
    }
}

fn convertF32BytesToF16BytesAlloc(allocator: std.mem.Allocator, bytes: []const u8) ![]u8 {
    if ((bytes.len % 4) != 0) return error.LengthMismatch;
    const n = bytes.len / 4;
    const out = try allocator.alloc(u8, n * 2);
    for (0..n) |i| {
        const bits = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
        const f: f32 = @bitCast(bits);
        const h: f16 = @floatCast(f);
        std.mem.writeInt(u16, out[i * 2 ..][0..2], @bitCast(h), .little);
    }
    return out;
}

const UploadedTensor = struct { va: u64, is_bf16: bool };

fn uploadNormF16OrBf16(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    res: SafetensorsDir.LookupResult,
) !UploadedTensor {
    if (res.meta.dtype == .f32) {
        const f16_bytes = try convertF32BytesToF16BytesAlloc(allocator, res.bytes);
        defer allocator.free(f16_bytes);
        const s = try arena.allocUpload(device, f16_bytes, 256);
        return .{ .va = s.va, .is_bf16 = false };
    }
    return uploadRawF16OrBf16(device, arena, res);
}

fn uploadRawF16OrBf16(
    device: hal.DeviceHAL,
    arena: *VramArena,
    res: SafetensorsDir.LookupResult,
) !UploadedTensor {
    if (res.meta.dtype != .bf16 and res.meta.dtype != .f16) return error.UnsupportedDType;
    const s = try arena.allocUpload(device, res.bytes, 256);
    return .{ .va = s.va, .is_bf16 = (res.meta.dtype == .bf16) };
}

fn uploadHi2MatrixFromBlob(
    device: hal.DeviceHAL,
    arena: *VramArena,
    blob: []const u8,
    with_gpu_desc: bool,
) !Hi2MatrixGpu {
    const b_slice = try arena.allocUpload(device, blob, 256);
    var desc_arr: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(blob, b_slice.va, &desc_arr);
    const d_va: u64 = if (with_gpu_desc) blk: {
        const ds = try arena.allocUpload(device, std.mem.asBytes(&desc_arr[0]), 128);
        break :blk ds.va;
    } else 0;
    return .{ .desc = desc_arr[0], .desc_va = d_va, .blob_bytes = blob.len };
}

fn loadHi2MatrixFromDir(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    dir: *SafetensorsDir,
    prefix: []const u8,
    mc: *const model_config.ModelConfig,
    with_gpu_desc: bool,
) !Hi2MatrixGpu {
    const blob = try hi2_blob.packSingleHi2V6BlobFromDir(
        allocator,
        dir,
        prefix,
        mc.hi2_rot_in,
        mc.hi2_rot_out,
        mc.hi2_outer_svh,
        mc.hi2_col_seed,
        mc.hi2_row_seed,
        mc.hi2_blk_k,
    );
    defer allocator.free(blob);
    return uploadHi2MatrixFromBlob(device, arena, blob, with_gpu_desc);
}

fn loadMatrixFromDir(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    dir: *SafetensorsDir,
    prefix: []const u8,
    mc: *const model_config.ModelConfig,
    with_gpu_desc: bool,
) !MatrixGpu {
    if (mc.quant_format.isHi2V6()) {
        return .{ .hi2_v6 = try loadHi2MatrixFromDir(allocator, device, arena, dir, prefix, mc, with_gpu_desc) };
    }
    var nb: [256]u8 = undefined;
    const w_res = try reqTensor(dir, try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}));
    if (w_res.meta.ndim != 2) return error.InvalidWeightShape;
    const n_rows: u32 = @intCast(w_res.meta.shape[0]);
    const raw_cols: u32 = @intCast(w_res.meta.shape[1]);

    if (w_res.meta.dtype == .bf16 or w_res.meta.dtype == .f16) {
        const is_bf16 = (w_res.meta.dtype == .bf16);
        const w_s = try arena.allocUpload(device, w_res.bytes, 256);
        return .{ .dense = .{
            .va = w_s.va,
            .n_rows = n_rows,
            .k_cols = raw_cols,
            .is_bf16 = is_bf16,
            .fp16_range_safe = if (is_bf16) bf16BytesFitFp16(w_res.bytes) else true,
        } };
    }
    const s_res = (try mtp_mod.MtpWeights.getScaleTensor(dir, prefix)) orelse return error.MissingQuantScale;
    if (s_res.meta.dtype != .f8_e8m0 and s_res.meta.dtype != .u8) return error.InvalidScaleDType;
    if (s_res.meta.ndim != 2) return error.InvalidScaleShape;

    if (mtp_mod.isMxfp8WeightTensor(w_res.meta.dtype, n_rows, raw_cols, s_res.meta.shape[0], s_res.meta.shape[1], mc.quant_format)) {
        const tiled_rows = (n_rows + 31) / 32;
        const scale_2d32 = (s_res.meta.shape[0] == tiled_rows and n_rows != tiled_rows);
        if (!scale_2d32 and s_res.meta.shape[0] != n_rows) return error.InvalidScaleShape;
        if (s_res.meta.shape[1] != raw_cols / 32) return error.InvalidScaleShape;
        const q_s = try arena.allocUpload(device, w_res.bytes, 256);
        const sc_s = try arena.allocUpload(device, s_res.bytes, 256);
        return .{ .mxfp8 = .{
            .q_va = q_s.va,
            .sc_va = sc_s.va,
            .n_rows = n_rows,
            .k_cols = raw_cols,
            .group_size = 32,
            .scale_2d32 = scale_2d32,
        } };
    }
    if (w_res.meta.dtype == .i8 or w_res.meta.dtype == .u8) {
        const k_cols = raw_cols * 2;
        if (s_res.meta.shape[0] != n_rows or s_res.meta.shape[1] != k_cols / 32) return error.InvalidScaleShape;
        const q_s = try arena.allocUpload(device, w_res.bytes, 256);
        const sc_s = try arena.allocUpload(device, s_res.bytes, 256);
        return .{ .mxfp4 = .{
            .q_va = q_s.va,
            .sc_va = sc_s.va,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .group_size = 32,
            .scale_2d32 = false,
        } };
    }
    return error.InvalidWeightDType;
}

fn measureMatrixBytes(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    mc: *const model_config.ModelConfig,
    prefix: []const u8,
) !usize {
    if (mc.quant_format.isHi2V6()) {
        return @intCast(try hi2_blob.measureSingleHi2V6BlobBytes(dir, prefix, mc.hi2_rot_in, mc.hi2_blk_k));
    }
    var nb: [256]u8 = undefined;
    var w_loc = (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix}))) orelse return error.MissingTensor;
    defer w_loc.deinit(allocator);
    var total: usize = w_loc.byte_len + 512;
    if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "{s}.scale", .{prefix}))) |*sl_in| {
        var sl = sl_in.*;
        defer sl.deinit(allocator);
        total += sl.byte_len + 512;
    } else if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "{s}.weight_scale_inv", .{prefix}))) |*sl_in| {
        var sl = sl_in.*;
        defer sl.deinit(allocator);
        total += sl.byte_len + 512;
    }
    return total;
}

fn reqLocation(allocator: std.mem.Allocator, dir: *SafetensorsDir, name: []const u8) !SafetensorsDir.TensorLocation {
    return (try dir.getTensorLocation(allocator, name)) orelse return error.MissingTensor;
}

fn reqScaleLocation(allocator: std.mem.Allocator, dir: *SafetensorsDir, prefix: []const u8) !SafetensorsDir.TensorLocation {
    var nb: [256]u8 = undefined;
    if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "{s}.scale", .{prefix}))) |loc| return loc;
    if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "{s}.weight_scale_inv", .{prefix}))) |loc| return loc;
    return error.MissingQuantScale;
}

fn preadLocationF32Alloc(allocator: std.mem.Allocator, loc: *const SafetensorsDir.TensorLocation) ![]f32 {
    const raw = try engram_mod.preadFileRangeAlloc(allocator, loc.shard_path, loc.file_offset, loc.byte_len);
    defer allocator.free(raw);
    var n: usize = 1;
    for (loc.shapeSlice()) |d| n *= d;
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    switch (loc.dtype) {
        .f32 => {
            if (raw.len != n * 4) return error.LengthMismatch;
            @memcpy(std.mem.sliceAsBytes(out), raw);
        },
        .f16 => {
            if (raw.len != n * 2) return error.LengthMismatch;
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                out[i] = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .bf16 => {
            if (raw.len != n * 2) return error.LengthMismatch;
            for (0..n) |i| {
                const bits: u32 = @as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16;
                out[i] = @bitCast(bits);
            }
        },
        else => return error.UnsupportedDType,
    }
    return out;
}

fn loadEngramMxfp8ViaPread(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *VramArena,
    dir: *const SafetensorsDir,
    prefix: []const u8,
) !mtp_mod.Mxfp8MatrixGpu {
    var nb: [256]u8 = undefined;
    const w_name = try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix});
    var w_loc = (try dir.getTensorLocation(allocator, w_name)) orelse return error.MissingEngramWeights;
    defer w_loc.deinit(allocator);
    const s_name = try std.fmt.bufPrint(&nb, "{s}.scale", .{prefix});
    var s_loc = (try dir.getTensorLocation(allocator, s_name)) orelse return error.MissingEngramWeights;
    defer s_loc.deinit(allocator);

    if (w_loc.dtype != .f8_e4m3 or s_loc.dtype != .f8_e8m0) return error.UnsupportedDType;
    if (w_loc.ndim != 2) return error.InvalidShape;
    const n_rows: u32 = @intCast(w_loc.shape[0]);
    const k_cols: u32 = @intCast(w_loc.shape[1]);

    const w_raw = try engram_mod.preadFileRangeAlloc(allocator, w_loc.shard_path, w_loc.file_offset, w_loc.byte_len);
    defer allocator.free(w_raw);
    const s_raw = try engram_mod.preadFileRangeAlloc(allocator, s_loc.shard_path, s_loc.file_offset, s_loc.byte_len);
    defer allocator.free(s_raw);

    const q_slice = try arena.allocUpload(device, w_raw, 256);
    const sc_slice = try arena.allocUpload(device, s_raw, 256);
    const scale_2d32 = (s_loc.ndim >= 2 and s_loc.shape[0] * 32 == n_rows);
    return .{
        .q_va = q_slice.va,
        .sc_va = sc_slice.va,
        .n_rows = n_rows,
        .k_cols = k_cols,
        .group_size = 32,
        .scale_2d32 = scale_2d32,
    };
}

fn measureLayerBytes(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    mc: *const model_config.ModelConfig,
    layer: u32,
    with_engram: bool,
    include_routed_moe: bool,
) !usize {
    var nb: [256]u8 = undefined;
    var total: usize = 2 * 1024 * 1024; // descriptors + alignment slack
    const prefixes = [_][]const u8{
        "attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b",
        "ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2",
    };
    for (prefixes) |sfx| {
        const p = try std.fmt.bufPrint(&nb, "layers.{d}.{s}", .{ layer, sfx });
        total += try measureMatrixBytes(allocator, dir, mc, p);
    }
    total += 2 * 1024 * 1024; // wo_a group header/desc slack
    if (include_routed_moe) {
        for (0..mc.n_routed_experts) |e| {
            inline for (.{ "w1", "w3", "w2" }) |part| {
                const p = try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.{s}", .{ layer, e, part });
                total += try measureMatrixBytes(allocator, dir, mc, p);
                total += 512;
            }
        }
    }
    const ratio = ds41_cfg.compressRatioAt(mc, layer);
    if (ratio > 0 and ds41_cfg.isKvSourceLayer(mc, layer)) {
        const p_wkv = try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wkv", .{layer});
        total += try measureMatrixBytes(allocator, dir, mc, p_wkv);
        if (ratio > 1) {
            const p_wg = try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wgate", .{layer});
            total += try measureMatrixBytes(allocator, dir, mc, p_wg);
        }
        const p_wk = try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wk", .{layer});
        total += try measureMatrixBytes(allocator, dir, mc, p_wk);
    }
    if (ratio > 0 and ds41_cfg.isIndexSourceLayer(mc, layer)) {
        const p_qb = try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wq_b", .{layer});
        total += try measureMatrixBytes(allocator, dir, mc, p_qb);
        const p_wp = try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.weights_proj", .{layer});
        total += try measureMatrixBytes(allocator, dir, mc, p_wp);
    }
    // Add dense/norm/mHC/router tensors bytes directly from safetensors metadata
    const dense_names = [_][]const u8{
        "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
        "hc_ffn_fn",  "hc_ffn_base",  "hc_ffn_scale",
        "attn_norm.weight", "attn.q_norm.weight", "attn.kv_norm.weight", "attn.attn_sink",
        "ffn_norm.weight", "ffn.gate.weight", "ffn.gate.bias",
        "attn.compressor.norm.weight", "attn.indexer.k_norm.weight",
    };
    for (dense_names) |dn| {
        const k = try std.fmt.bufPrint(&nb, "layers.{d}.{s}", .{ layer, dn });
        if (try dir.getTensor(k)) |tr| {
            total += tr.meta.numel() * 4 + 512;
        }
    }
    if (with_engram) {
        if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.wkv.weight", .{layer}))) |*loc_in| {
            var loc = loc_in.*;
            defer loc.deinit(allocator);
            total += loc.byte_len + 1024;
        }
        if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.wkv.scale", .{layer}))) |*loc_in| {
            var loc = loc_in.*;
            defer loc.deinit(allocator);
            total += loc.byte_len + 1024;
        }
        if (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.q_weight", .{layer}))) |*loc_in| {
            var loc = loc_in.*;
            defer loc.deinit(allocator);
            total += loc.byte_len * 2 + 1024;
        }
    }
    return total;
}

fn reqTensor(dir: *SafetensorsDir, name: []const u8) !SafetensorsDir.LookupResult {
    return (try dir.getTensor(name)) orelse return error.MissingTensor;
}

pub fn isUnsupportedPackPath(model_path: []const u8) bool {
    return std.mem.endsWith(u8, model_path, ".hix2pack") or
        std.mem.endsWith(u8, model_path, ".fitq") or
        std.mem.endsWith(u8, model_path, ".gguf");
}

pub fn loadFromDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    mem_kind: hal.MemKind,
    model_dir: []const u8,
    mc: model_config.ModelConfig,
    out_log: anytype,
) !DeepSeek41Weights {
    return loadFromDirWithOptions(allocator, io, device, mem_kind, model_dir, mc, .{}, out_log);
}

pub fn loadFromDirWithOptions(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    mem_kind: hal.MemKind,
    model_dir: []const u8,
    mc: model_config.ModelConfig,
    opts: LoadOptions,
    out_log: anytype,
) !DeepSeek41Weights {
    _ = io;
    if (isUnsupportedPackPath(model_dir)) return error.UnsupportedPackFormat;
    if (!mc.quant_format.isHi2V6() and !mc.quant_format.isMxfp()) return error.UnsupportedQuantMethod;
    var dir = try SafetensorsDir.open(allocator, model_dir);
    defer dir.deinit();

    var nb: [256]u8 = undefined;
    var engram_rt_opt: ?engram_mod.EngramRuntimeData = null;
    errdefer if (engram_rt_opt) |*er| er.deinit();
    const has_engram_cfg = !opts.allow_no_engram and (mc.engram_layer_mask != 0 or mc.engram_layer_ids_len > 0);
    if (has_engram_cfg) {
        const default_tok = try std.fmt.allocPrint(allocator, "{s}/tokenizer.json", .{model_dir});
        defer allocator.free(default_tok);
        const tok_path = opts.tokenizer_path orelse default_tok;
        var tok = try tokenizer_mod.BpeTokenizer.loadFromFile(allocator, tok_path);
        defer tok.deinit();
        var tmap = try engram_mod.buildCompressedTokenMap(allocator, &tok);
        errdefer tmap.deinit(allocator);
        const layout = try engram_mod.EngramLayout.fromConfig(&mc, &tmap);
        var nvme = engram_mod.EngramNvmeStore.init(allocator);
        errdefer nvme.deinit();

        for (0..layout.n_layers) |ei| {
            const lid = layout.layers[ei].layer_id;
            var w_loc = (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.embed.weight", .{lid}))) orelse
                return error.MissingEngramWeights;
            defer w_loc.deinit(allocator);
            var s_loc = (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.embed.scale", .{lid}))) orelse
                return error.MissingEngramWeights;
            defer s_loc.deinit(allocator);
            if (w_loc.dtype != .f8_e4m3 or s_loc.dtype != .f8_e8m0) return error.UnsupportedDType;
            if (w_loc.ndim != 2 or s_loc.ndim != 2) return error.InvalidShape;
            if (w_loc.shape[0] != layout.layers[ei].num_embeddings) return error.InvalidEngramTableRows;
            try nvme.registerLayerTable(
                ei,
                w_loc.shard_path,
                w_loc.file_offset,
                s_loc.shard_path,
                s_loc.file_offset,
                @intCast(w_loc.shape[0]),
                @intCast(w_loc.shape[1]),
                @intCast(s_loc.shape[1]),
            );
        }
        try out_log.print("[dsv41-engram] attached {d} NVMe MXFP8 tables (compressed_vocab={d})\n", .{
            layout.n_layers,
            tmap.compressed_vocab_size,
        });
        try out_log.flush();
        engram_rt_opt = .{
            .tmap = tmap,
            .layout = layout,
            .nvme = nvme,
        };
    }

    const emb_res = try reqTensor(&dir, "embed.weight");
    const head_res = try reqTensor(&dir, "head.weight");
    const norm_res = try reqTensor(&dir, "norm.weight");

    const glob_size = emb_res.bytes.len + head_res.bytes.len + norm_res.bytes.len + 64 * 1024;
    var globals_arena = try VramArena.init(device, 0, glob_size, mem_kind);
    errdefer globals_arena.deinit(device);

    const emb = try uploadRawF16OrBf16(device, &globals_arena, emb_res);
    const head = try uploadRawF16OrBf16(device, &globals_arena, head_res);
    const norm = try uploadNormF16OrBf16(allocator, device, &globals_arena, norm_res);
    dir.releaseShards();
    try out_log.print("[dsv41-weights] globals resident={d:.2} GiB\n", .{
        @as(f64, @floatFromInt(globals_arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0),
    });
    try out_log.flush();

    const layers = try allocator.alloc(LayerWeights, mc.num_hidden_layers);
    errdefer allocator.free(layers);
    var initialized_layers: usize = 0;
    errdefer {
        for (layers[0..initialized_layers]) |*lay| {
            allocator.free(lay.wo_a_groups);
            lay.arena.deinit(device);
        }
    }

    var total_vram: u64 = globals_arena.usedBytes();
    const o_groups: usize = ds41_cfg.oGroups(&mc);
    const o_rank: u32 = mc.o_lora_rank;
    const o_grp_in: u32 = (mc.num_attention_heads * mc.head_dim) / @as(u32, @intCast(o_groups));
    const ne: usize = mc.n_routed_experts;
    const is_mxfp_ckpt = mc.quant_format.isMxfp();

    var mtp_opt: ?mtp_mod.MtpWeights = null;
    errdefer if (mtp_opt) |*m| m.deinit();
    const has_mtp_files = mtp_mod.MtpWeights.hasMtpInDir(&dir);
    const want_mtp = switch (opts.speculator_mode) {
        .none => false,
        .mtp, .dspark => true,
        .auto => has_mtp_files,
        else => return error.UnsupportedSpeculatorMode,
    };
    if (want_mtp) {
        if (!has_mtp_files) return error.MissingMtpWeights;
        mtp_opt = try mtp_mod.MtpWeights.loadFromDir(allocator, device, mem_kind, &dir, &mc, out_log);
        total_vram += mtp_opt.?.total_vram_bytes;
    }

    var moe_is_mxfp4 = true;
    if (is_mxfp_ckpt and ne > 0 and mc.num_hidden_layers > 0) {
        var e0_loc = try reqLocation(allocator, &dir, "layers.0.ffn.experts.0.w1.weight");
        defer e0_loc.deinit(allocator);
        moe_is_mxfp4 = (e0_loc.dtype == .i8 or (e0_loc.dtype == .u8 and e0_loc.shapeSlice().len == 2 and e0_loc.shape[1] == mc.hidden_size / 2));
    }

    var resident_moe_layers: u32 = mc.num_hidden_layers;
    var moe_pool_opt: ?*MxfpNvmeExpertPool = null;
    errdefer if (moe_pool_opt) |p| {
        p.deinit();
        allocator.destroy(p);
    };

    if (is_mxfp_ckpt and mc.num_hidden_layers > 0 and ne > 0) {
        const w13_q_bytes: usize = if (moe_is_mxfp4) @as(usize, mc.intermediate_size) * (mc.hidden_size / 2) else @as(usize, mc.intermediate_size) * mc.hidden_size;
        const w13_sc_bytes: usize = @as(usize, mc.intermediate_size) * (mc.hidden_size / 32);
        const w2_q_bytes: usize = if (moe_is_mxfp4) @as(usize, mc.hidden_size) * (mc.intermediate_size / 2) else @as(usize, mc.hidden_size) * mc.intermediate_size;
        const w2_sc_bytes: usize = @as(usize, mc.hidden_size) * (mc.intermediate_size / 32);
        const per_exp_bytes = w13_q_bytes * 2 + w13_sc_bytes * 2 + w2_q_bytes + w2_sc_bytes;
        const per_moe_layer_bytes = ne * (per_exp_bytes + 512);

        if (opts.moe_offload_pct) |pct| {
            const clamped_pct = @min(pct, @as(u8, 100));
            resident_moe_layers = (mc.num_hidden_layers * (@as(u32, 100) - clamped_pct)) / 100;
        } else {
            const vram_budget = device.gpuInfo(0).vram_bytes;
            if (vram_budget > 0) {
                var non_routed_bytes: usize = 0;
                for (0..mc.num_hidden_layers) |li| {
                    const l: u32 = @intCast(li);
                    const has_e = if (engram_rt_opt) |*er| er.layout.slotForLayer(l) != null else false;
                    non_routed_bytes += try measureLayerBytes(allocator, &dir, &mc, l, has_e, false);
                }
                const fixed_bytes: usize = @as(usize, @intCast(total_vram)) + non_routed_bytes + opts.kv_reserve_bytes + 2 * 1024 * 1024 * 1024;
                const full_bytes: usize = fixed_bytes + mc.num_hidden_layers * per_moe_layer_bytes;
                if (full_bytes > vram_budget) {
                    const default_slots: u32 = @max(mc.n_routed_experts, @as(u32, 1280));
                    const est_slots: usize = opts.moe_pool_slots orelse default_slots;
                    const pool_est = est_slots * per_exp_bytes + 64 * 1024;
                    const avail = if (vram_budget > fixed_bytes + pool_est) vram_budget - fixed_bytes - pool_est else 0;
                    resident_moe_layers = @min(mc.num_hidden_layers, @as(u32, @intCast(avail / per_moe_layer_bytes)));
                }
            }
        }

        if (resident_moe_layers < mc.num_hidden_layers) {
            const n_offloaded: u32 = mc.num_hidden_layers - resident_moe_layers;
            const total_off_exp: u32 = n_offloaded * mc.n_routed_experts;
            const default_slots: u32 = @min(@as(u32, 1280), @max(mc.n_routed_experts, total_off_exp));
            const pool_slots: u32 = opts.moe_pool_slots orelse default_slots;
            const pool_ptr = try allocator.create(MxfpNvmeExpertPool);
            {
                errdefer allocator.destroy(pool_ptr);
                pool_ptr.* = try MxfpNvmeExpertPool.init(
                    allocator,
                    device,
                    mem_kind,
                    n_offloaded,
                    mc.n_routed_experts,
                    mc.intermediate_size,
                    mc.hidden_size,
                    moe_is_mxfp4,
                    pool_slots,
                );
            }
            moe_pool_opt = pool_ptr;
            total_vram += pool_ptr.arena.usedBytes();
            try out_log.print("[dsv41-weights] hybrid MoE: resident_layers={d}/{d} offloaded={d} nvme_pool_slots={d} ({d:.2} GiB)\n", .{
                resident_moe_layers,
                mc.num_hidden_layers,
                n_offloaded,
                pool_slots,
                @as(f64, @floatFromInt(pool_ptr.arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0),
            });
            try out_log.flush();
        }
    }

    for (0..mc.num_hidden_layers) |li| {
        const l: u32 = @intCast(li);
        const engram_slot: ?usize = if (engram_rt_opt) |*er| er.layout.slotForLayer(l) else null;
        const is_moe_resident = (!is_mxfp_ckpt) or (l < resident_moe_layers);
        const l_bytes = try measureLayerBytes(allocator, &dir, &mc, l, engram_slot != null, is_moe_resident);
        var l_arena = try VramArena.init(device, 0, l_bytes, mem_kind);
        errdefer l_arena.deinit(device);

        const hc_attn = MhcGpu{
            .fn_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.hc_attn_fn", .{l}))),
            .base_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.hc_attn_base", .{l}))),
            .scale_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.hc_attn_scale", .{l}))),
        };
        const hc_ffn = MhcGpu{
            .fn_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.hc_ffn_fn", .{l}))),
            .base_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.hc_ffn_base", .{l}))),
            .scale_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.hc_ffn_scale", .{l}))),
        };

        const attn_norm = try uploadNormF16OrBf16(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn_norm.weight", .{l})));
        const q_norm = try uploadNormF16OrBf16(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.q_norm.weight", .{l})));
        const kv_norm = try uploadNormF16OrBf16(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.kv_norm.weight", .{l})));
        const attn_sink_va = try uploadDenseConvertedF32(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.attn_sink", .{l})));

        const wq_a = try loadMatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wq_a", .{l}), &mc, true);
        const wq_b = try loadMatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wq_b", .{l}), &mc, true);
        const wkv = try loadMatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wkv", .{l}), &mc, true);
        const wo_b = try loadMatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wo_b", .{l}), &mc, true);

        const wo_a_groups = try allocator.alloc(MatrixGpu, o_groups);
        errdefer allocator.free(wo_a_groups);
        var wo_a_descs_va: u64 = 0;
        if (!is_mxfp_ckpt) {
            const wo_a_full = try hi2_blob.packSingleHi2V6BlobFromDir(
                allocator,
                &dir,
                try std.fmt.bufPrint(&nb, "layers.{d}.attn.wo_a", .{l}),
                mc.hi2_rot_in,
                mc.hi2_rot_out,
                mc.hi2_outer_svh,
                mc.hi2_col_seed,
                mc.hi2_row_seed,
                mc.hi2_blk_k,
            );
            defer allocator.free(wo_a_full);
            const wo_a_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, o_groups);
            defer allocator.free(wo_a_descs);
            for (0..o_groups) |g| {
                const sub_blob = try hi2_v6.sliceHi2V6BlobRowSharded(allocator, wo_a_full, @intCast(g * o_rank), o_rank);
                defer allocator.free(sub_blob);
                const gm = try uploadHi2MatrixFromBlob(device, &l_arena, sub_blob, true);
                wo_a_groups[g] = .{ .hi2_v6 = gm };
                wo_a_descs[g] = gm.desc;
            }
            wo_a_descs_va = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(wo_a_descs), 256)).va;
        } else {
            const wo_a_mat = try loadMatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.wo_a", .{l}), &mc, false);
            switch (wo_a_mat) {
                .mxfp8 => |m| {
                    if (o_rank % 32 != 0 or o_grp_in % 32 != 0) return error.UnsupportedModelDimensions;
                    const q_stride: u64 = @as(u64, o_rank) * o_grp_in;
                    const sc_stride: u64 = if (m.scale_2d32)
                        @as(u64, o_rank / 32) * (o_grp_in / 32)
                    else
                        @as(u64, o_rank) * (o_grp_in / 32);
                    for (0..o_groups) |g| {
                        wo_a_groups[g] = .{ .mxfp8 = .{
                            .q_va = m.q_va + g * q_stride,
                            .sc_va = m.sc_va + g * sc_stride,
                            .n_rows = o_rank,
                            .k_cols = o_grp_in,
                            .group_size = m.group_size,
                            .scale_2d32 = m.scale_2d32,
                        } };
                    }
                },
                .mxfp4 => |m| {
                    if (o_rank % 32 != 0 or o_grp_in % 32 != 0) return error.UnsupportedModelDimensions;
                    const q_stride: u64 = @as(u64, o_rank) * (o_grp_in / 2);
                    const sc_stride: u64 = @as(u64, o_rank) * (o_grp_in / 32);
                    for (0..o_groups) |g| {
                        wo_a_groups[g] = .{ .mxfp4 = .{
                            .q_va = m.q_va + g * q_stride,
                            .sc_va = m.sc_va + g * sc_stride,
                            .n_rows = o_rank,
                            .k_cols = o_grp_in,
                            .group_size = m.group_size,
                            .scale_2d32 = false,
                        } };
                    }
                },
                .dense => |m| {
                    for (0..o_groups) |g| {
                        wo_a_groups[g] = sliceDenseWoAGroup(m, g, o_rank, o_grp_in);
                    }
                },
                else => return error.InvalidWeightDType,
            }
        }

        const ratio = ds41_cfg.compressRatioAt(&mc, l);
        const is_kv_src = (ratio > 0) and ds41_cfg.isKvSourceLayer(&mc, l);
        const is_idx_src = (ratio > 0) and ds41_cfg.isIndexSourceLayer(&mc, l);

        var comp_opt: ?CompressorGpu = null;
        if (is_kv_src) {
            const c_wkv = try loadMatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wkv", .{l}), &mc, true);
            const c_wgate = if (ratio > 1)
                try loadMatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.wgate", .{l}), &mc, true)
            else
                null;
            const c_norm = try uploadNormF16OrBf16(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.compressor.norm.weight", .{l})));
            comp_opt = .{ .wkv = c_wkv, .wgate = c_wgate, .norm_va = c_norm.va, .norm_is_bf16 = c_norm.is_bf16 };
        }

        var idx_opt: ?IndexerGpu = null;
        if (is_idx_src) {
            const i_qb = try loadMatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wq_b", .{l}), &mc, true);
            const i_wp = try loadMatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.weights_proj", .{l}), &mc, true);
            var i_wk: ?MatrixGpu = null;
            var kn_va: u64 = 0;
            var kn_bf16 = true;
            if (is_kv_src) {
                i_wk = try loadMatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.wk", .{l}), &mc, true);
                const kn = try uploadNormF16OrBf16(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.attn.indexer.k_norm.weight", .{l})));
                kn_va = kn.va;
                kn_bf16 = kn.is_bf16;
            }
            idx_opt = .{ .wq_b = i_qb, .weights_proj = i_wp, .wk = i_wk, .k_norm_va = kn_va, .k_norm_is_bf16 = kn_bf16 };
        }

        const ffn_norm = try uploadNormF16OrBf16(allocator, device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn_norm.weight", .{l})));
        const gate_w = try uploadRawF16OrBf16(device, &l_arena, try reqTensor(&dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.gate.weight", .{l})));
        const gate_bias_va: u64 = if (try dir.getTensor(try std.fmt.bufPrint(&nb, "layers.{d}.ffn.gate.bias", .{l}))) |br|
            try uploadDenseConvertedF32(allocator, device, &l_arena, br)
        else
            0;

        const sh_w1 = try loadMatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.shared_experts.w1", .{l}), &mc, true);
        const sh_w3 = try loadMatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.shared_experts.w3", .{l}), &mc, true);
        const shared_w13_descs_va: u64 = if (!is_mxfp_ckpt) blk_sh: {
            const sh_w13_descs = [2]abi.Hix2Hi2V6Desc{ sh_w1.hi2_v6.desc, sh_w3.hi2_v6.desc };
            break :blk_sh (try l_arena.allocUpload(device, std.mem.sliceAsBytes(&sh_w13_descs), 256)).va;
        } else 0;
        const shared_w13_has_cb3 = (!is_mxfp_ckpt) and
            (((sh_w1.hi2_v6.desc.flags | sh_w3.hi2_v6.desc.flags) & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0);
        const sh_w2 = try loadMatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.shared_experts.w2", .{l}), &mc, true);

        var w1_descs_va: u64 = 0;
        var w3_descs_va: u64 = 0;
        var w2_descs_va: u64 = 0;
        var layer_moe_has_blk_scales = false;
        var layer_moe_has_cb3 = false;
        var layer_moe_all_soa_shfl = (!is_mxfp_ckpt and is_moe_resident and ne > 0);
        var experts_w1_q_va: u64 = 0;
        var experts_w1_sc_va: u64 = 0;
        var experts_w3_q_va: u64 = 0;
        var experts_w3_sc_va: u64 = 0;
        var experts_w2_q_va: u64 = 0;
        var experts_w2_sc_va: u64 = 0;
        var w13_weight_stride: u32 = 0;
        var w13_scales_stride: u32 = 0;
        var w2_weight_stride: u32 = 0;
        var w2_scales_stride: u32 = 0;
        var moe_pool_layer_idx: u32 = 0;

        if (!is_mxfp_ckpt) {
            const w1_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, ne);
            defer allocator.free(w1_descs);
            const w3_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, ne);
            defer allocator.free(w3_descs);
            const w2_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, ne);
            defer allocator.free(w2_descs);

            for (0..ne) |ei| {
                const w1 = (try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w1", .{ l, ei }), &mc, false)).desc;
                const w3 = (try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w3", .{ l, ei }), &mc, false)).desc;
                const w2 = (try loadHi2MatrixFromDir(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.experts.{d}.w2", .{ l, ei }), &mc, false)).desc;
                w1_descs[ei] = w1;
                w3_descs[ei] = w3;
                w2_descs[ei] = w2;
                if (w1.blk_k != 0 or w3.blk_k != 0 or w2.blk_k != 0) layer_moe_has_blk_scales = true;
                if (((w1.flags | w3.flags | w2.flags) & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0) layer_moe_has_cb3 = true;
                if (layer_moe_all_soa_shfl) {
                    const ShflCheck = struct {
                        fn ok(d: abi.Hix2Hi2V6Desc) bool {
                            if ((d.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0 or
                                (d.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0 or
                                d.blk_k != 0 or d.n_words > 32 or
                                ((d.k_cols >> 4) & 7) != 0 or (d.codes_va & 15) != 0) return false;
                            return switch (d.uniform_cid) {
                                1, 2, 5, 6, 17, 33, 38 => true,
                                else => false,
                            };
                        }
                    };
                    if (!ShflCheck.ok(w1) or !ShflCheck.ok(w3) or !ShflCheck.ok(w2)) {
                        layer_moe_all_soa_shfl = false;
                    }
                }
            }
            w1_descs_va = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(w1_descs), 256)).va;
            w3_descs_va = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(w3_descs), 256)).va;
            w2_descs_va = (try l_arena.allocUpload(device, std.mem.sliceAsBytes(w2_descs), 256)).va;
        } else if (is_moe_resident) {
            var lay_pbuf: [64]u8 = undefined;
            const lay_pref = try std.fmt.bufPrint(&lay_pbuf, "layers.{d}", .{l});
            const exp_w1 = try mtp_mod.MtpWeights.uploadStackedMxfpExperts(allocator, device, &l_arena, &dir, lay_pref, mc.n_routed_experts, "w1", mc.intermediate_size, mc.hidden_size, moe_is_mxfp4);
            const exp_w3 = try mtp_mod.MtpWeights.uploadStackedMxfpExperts(allocator, device, &l_arena, &dir, lay_pref, mc.n_routed_experts, "w3", mc.intermediate_size, mc.hidden_size, moe_is_mxfp4);
            const exp_w2 = try mtp_mod.MtpWeights.uploadStackedMxfpExperts(allocator, device, &l_arena, &dir, lay_pref, mc.n_routed_experts, "w2", mc.hidden_size, mc.intermediate_size, moe_is_mxfp4);
            experts_w1_q_va = exp_w1.q_va;
            experts_w1_sc_va = exp_w1.sc_va;
            experts_w3_q_va = exp_w3.q_va;
            experts_w3_sc_va = exp_w3.sc_va;
            experts_w2_q_va = exp_w2.q_va;
            experts_w2_sc_va = exp_w2.sc_va;
            w13_weight_stride = exp_w1.weight_stride_u32;
            w13_scales_stride = exp_w1.scales_stride;
            w2_weight_stride = exp_w2.weight_stride_u32;
            w2_scales_stride = exp_w2.scales_stride;
        } else {
            const pool = moe_pool_opt.?;
            moe_pool_layer_idx = l - resident_moe_layers;
            for (0..ne) |ei| {
                const eid: u32 = @intCast(ei);
                var p1: [160]u8 = undefined;
                var p3: [160]u8 = undefined;
                var p2: [160]u8 = undefined;
                const pref1 = try std.fmt.bufPrint(&p1, "layers.{d}.ffn.experts.{d}.w1", .{ l, ei });
                const pref3 = try std.fmt.bufPrint(&p3, "layers.{d}.ffn.experts.{d}.w3", .{ l, ei });
                const pref2 = try std.fmt.bufPrint(&p2, "layers.{d}.ffn.experts.{d}.w2", .{ l, ei });
                var wb1: [176]u8 = undefined;
                var wb3: [176]u8 = undefined;
                var wb2: [176]u8 = undefined;
                var w1_q = try reqLocation(allocator, &dir, try std.fmt.bufPrint(&wb1, "{s}.weight", .{pref1}));
                defer w1_q.deinit(allocator);
                var w1_sc = try reqScaleLocation(allocator, &dir, pref1);
                defer w1_sc.deinit(allocator);
                var w3_q = try reqLocation(allocator, &dir, try std.fmt.bufPrint(&wb3, "{s}.weight", .{pref3}));
                defer w3_q.deinit(allocator);
                var w3_sc = try reqScaleLocation(allocator, &dir, pref3);
                defer w3_sc.deinit(allocator);
                var w2_q = try reqLocation(allocator, &dir, try std.fmt.bufPrint(&wb2, "{s}.weight", .{pref2}));
                defer w2_q.deinit(allocator);
                var w2_sc = try reqScaleLocation(allocator, &dir, pref2);
                defer w2_sc.deinit(allocator);
                try pool.registerExpertLoc(moe_pool_layer_idx, eid, &w1_q, &w1_sc, &w3_q, &w3_sc, &w2_q, &w2_sc);
            }
            experts_w1_q_va = pool.w1_q_s.va;
            experts_w1_sc_va = pool.w1_sc_s.va;
            experts_w3_q_va = pool.w3_q_s.va;
            experts_w3_sc_va = pool.w3_sc_s.va;
            experts_w2_q_va = pool.w2_q_s.va;
            experts_w2_sc_va = pool.w2_sc_s.va;
            w13_weight_stride = pool.w13_weight_stride;
            w13_scales_stride = pool.w13_scales_stride;
            w2_weight_stride = pool.w2_weight_stride;
            w2_scales_stride = pool.w2_scales_stride;
        }

        var engram_lay_opt: ?EngramLayerWeights = null;
        if (engram_slot) |es| {
            var q_loc = (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.q_weight", .{l}))) orelse
                return error.MissingEngramWeights;
            defer q_loc.deinit(allocator);
            var k_loc = (try dir.getTensorLocation(allocator, try std.fmt.bufPrint(&nb, "layers.{d}.engram.k_weight", .{l}))) orelse
                return error.MissingEngramWeights;
            defer k_loc.deinit(allocator);
            const q_f32 = try preadLocationF32Alloc(allocator, &q_loc);
            defer allocator.free(q_f32);
            const k_f32 = try preadLocationF32Alloc(allocator, &k_loc);
            defer allocator.free(k_f32);
            if (q_f32.len != k_f32.len) return error.LengthMismatch;
            for (q_f32, k_f32) |*qv, kv| qv.* *= kv;
            const qk_slice = try l_arena.allocUpload(device, std.mem.sliceAsBytes(q_f32), 256);
            const e_wkv = try loadEngramMxfp8ViaPread(allocator, device, &l_arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.engram.wkv", .{l}));
            const tbl_hd: u32 = engram_rt_opt.?.nvme.tables[es].?.head_dim;
            engram_lay_opt = .{
                .slot = es,
                .embed_head_dim = tbl_hd,
                .wkv = e_wkv,
                .qk_weight_va = qk_slice.va,
            };
        }

        total_vram += l_arena.usedBytes();
        if (!is_mxfp_ckpt or (l + 1) % 8 == 0 or l + 1 == mc.num_hidden_layers) {
            dir.releaseShards();
        }
        if ((l + 1) % 5 == 0 or l == 0 or l + 1 == mc.num_hidden_layers) {
            try out_log.print("[dsv41-weights] loaded layer {d}/{d} (resident={d:.2} GiB)\n", .{
                l + 1, mc.num_hidden_layers, @as(f64, @floatFromInt(total_vram)) / (1024.0 * 1024.0 * 1024.0),
            });
            try out_log.flush();
        }
        layers[li] = .{
            .arena = l_arena,
            .hc_attn = hc_attn,
            .hc_ffn = hc_ffn,
            .attn_norm_va = attn_norm.va,
            .attn_norm_is_bf16 = attn_norm.is_bf16,
            .wq_a = wq_a,
            .q_norm_va = q_norm.va,
            .q_norm_is_bf16 = q_norm.is_bf16,
            .wq_b = wq_b,
            .wkv = wkv,
            .kv_norm_va = kv_norm.va,
            .kv_norm_is_bf16 = kv_norm.is_bf16,
            .wo_a_groups = wo_a_groups,
            .wo_a_descs_va = wo_a_descs_va,
            .wo_b = wo_b,
            .attn_sink_va = attn_sink_va,
            .compressor = comp_opt,
            .indexer = idx_opt,
            .ffn_norm_va = ffn_norm.va,
            .ffn_norm_is_bf16 = ffn_norm.is_bf16,
            .gate_w_va = gate_w.va,
            .gate_w_is_bf16 = gate_w.is_bf16,
            .gate_bias_va = gate_bias_va,
            .shared_w1 = sh_w1,
            .shared_w3 = sh_w3,
            .shared_w13_descs_va = shared_w13_descs_va,
            .shared_w2 = sh_w2,
            .w1_descs_va = w1_descs_va,
            .w3_descs_va = w3_descs_va,
            .w2_descs_va = w2_descs_va,
            .moe_has_blk_scales = layer_moe_has_blk_scales,
            .moe_has_cb3 = layer_moe_has_cb3,
            .moe_all_soa_shfl = layer_moe_all_soa_shfl,
            .shared_w13_has_cb3 = shared_w13_has_cb3,
            .moe_is_mxfp = is_mxfp_ckpt,
            .moe_is_mxfp4 = moe_is_mxfp4,
            .moe_resident = is_moe_resident,
            .moe_pool_layer_idx = moe_pool_layer_idx,
            .experts_w1_q_va = experts_w1_q_va,
            .experts_w1_sc_va = experts_w1_sc_va,
            .experts_w3_q_va = experts_w3_q_va,
            .experts_w3_sc_va = experts_w3_sc_va,
            .experts_w2_q_va = experts_w2_q_va,
            .experts_w2_sc_va = experts_w2_sc_va,
            .w13_weight_stride = w13_weight_stride,
            .w13_scales_stride = w13_scales_stride,
            .w2_weight_stride = w2_weight_stride,
            .w2_scales_stride = w2_scales_stride,
            .compress_ratio = ratio,
            .kv_source_slot = ds41_cfg.kvSourceSlotForLayer(&mc, l),
            .index_source_slot = ds41_cfg.indexSourceSlotForLayer(&mc, l),
            .is_kv_source = is_kv_src,
            .is_index_source = is_idx_src,
            .engram = engram_lay_opt,
        };
        initialized_layers += 1;
    }

    return .{
        .allocator = allocator,
        .device = device,
        .mc = mc,
        .globals_arena = globals_arena,
        .embed_va = emb.va,
        .embed_is_bf16 = emb.is_bf16,
        .head_va = head.va,
        .head_is_bf16 = head.is_bf16,
        .norm_va = norm.va,
        .norm_is_bf16 = norm.is_bf16,
        .layers = layers,
        .moe_pool = moe_pool_opt,
        .has_offloaded_moe = (moe_pool_opt != null),
        .engram = engram_rt_opt,
        .mtp = mtp_opt,
        .total_vram_bytes = total_vram,
    };
}

test "deepseek41 convertF32BytesToF16BytesAlloc converts FP32 norm weights cleanly" {
    const allocator = std.testing.allocator;
    const src = [_]f32{ 1.0, -0.5, 2.25, 0.125 };
    const dst = try convertF32BytesToF16BytesAlloc(allocator, std.mem.sliceAsBytes(&src));
    defer allocator.free(dst);
    try std.testing.expectEqual(@as(usize, 8), dst.len);
    for (src, 0..) |v, i| {
        const bits = std.mem.readInt(u16, dst[i * 2 ..][0..2], .little);
        const got: f32 = @floatCast(@as(f16, @bitCast(bits)));
        try std.testing.expectApproxEqAbs(v, got, 1e-3);
    }
    try std.testing.expectError(error.LengthMismatch, convertF32BytesToF16BytesAlloc(allocator, "123"));
}

test "deepseek41 isUnsupportedPackPath rejects standalone pack/fitq/gguf paths" {
    try std.testing.expect(isUnsupportedPackPath("/tmp/model.hix2pack"));
    try std.testing.expect(isUnsupportedPackPath("/tmp/model.fitq"));
    try std.testing.expect(isUnsupportedPackPath("/tmp/model.gguf"));
    try std.testing.expect(!isUnsupportedPackPath("/tmp/DeepSeek-V4.1-Flash"));
    try std.testing.expect(model_config.QuantFormat.hi2_v6_1.isHi2V6());
    try std.testing.expect(!model_config.QuantFormat.mxfp4_mxfp8.isHi2V6());
    try std.testing.expect(model_config.QuantFormat.mxfp4_mxfp8.isMxfp());
}

test "deepseek41 MxfpNvmeExpertPool caches hits, preserves pinned slots, and preads exact slices" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Minimal host-backed mock DeviceHAL so MxfpNvmeExpertPool can be verified on CPU without GPU hardware.
    const MockCtx = struct {
        allocs: std.ArrayList([]align(256) u8) = .empty,
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return .{ .backend = .cpu, .num_gpus = 1, .gpus = undefined };
        }
        fn deinit(_: *anyopaque) void {}
        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const buf = std.testing.allocator.alignedAlloc(u8, .fromByteUnits(256), bytes) catch return error.OutOfMemory;
            self.allocs.append(std.testing.allocator, buf) catch return error.OutOfMemory;
            return .{ .va = @intFromPtr(buf.ptr), .size = bytes, .handle = @intCast(self.allocs.items.len), .host_ptr = buf.ptr, .kind = kind, .dev_idx = dev };
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (buf.handle == 0) return;
            const idx: usize = @intCast(buf.handle - 1);
            if (idx < self.allocs.items.len and self.allocs.items[idx].len > 0) {
                std.testing.allocator.free(self.allocs.items[idx]);
                self.allocs.items[idx] = &.{};
            }
        }
        fn enablePeerAccess(_: *anyopaque, _: u32, _: u32, buf: hal.GpuBuf) hal.Error!u64 {
            return buf.va;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.Unsupported;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.Unsupported;
        }
        fn createQueue(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.Unsupported;
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
            return error.Unsupported;
        }
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
            return error.Unsupported;
        }
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn copyH2D(_: *anyopaque, buf: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
            @memcpy(buf.host_ptr.?[off..][0..src.len], src);
        }
        fn copyD2H(_: *anyopaque, dst: []u8, buf: hal.GpuBuf, off: usize) hal.Error!void {
            @memcpy(dst, buf.host_ptr.?[off..][0..dst.len]);
        }
        fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.Unsupported;
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 1;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 0;
        }
        fn gpuInfo(_: *anyopaque, dev: u32) hal.GpuInfo {
            return .{ .dev_idx = dev, .gpu_id = 0, .drm_render_minor = 0, .simd_count = 1, .gfx_target = 0 };
        }
        fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {
            return error.Unsupported;
        }
        fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {
            return error.Unsupported;
        }
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
    };
    const vt = hal.DeviceHAL.VTable{
        .initDevices = MockCtx.initDevices,
        .deinit = MockCtx.deinit,
        .allocMem = MockCtx.allocMem,
        .importDmabuf = MockCtx.importDmabuf,
        .freeMem = MockCtx.freeMem,
        .enablePeerAccess = MockCtx.enablePeerAccess,
        .loadHsaco = MockCtx.loadHsaco,
        .getKernel = MockCtx.getKernel,
        .createQueue = MockCtx.createQueue,
        .destroyQueue = MockCtx.destroyQueue,
        .submitKernel = MockCtx.submitKernel,
        .submitKernelEx = MockCtx.submitKernelEx,
        .flushQueue = MockCtx.flushQueue,
        .submitBarrier = MockCtx.submitBarrier,
        .waitSignal = MockCtx.waitSignal,
        .pollSignal = MockCtx.pollSignal,
        .submitCopyAsync = MockCtx.submitCopyAsync,
        .submitCopyBatchAsync = MockCtx.submitCopyBatchAsync,
        .copyH2D = MockCtx.copyH2D,
        .copyD2H = MockCtx.copyD2H,
        .allocSignal = MockCtx.allocSignal,
        .freeSignal = MockCtx.freeSignal,
        .simdCount = MockCtx.simdCount,
        .gfxTarget = MockCtx.gfxTarget,
        .gpuInfo = MockCtx.gpuInfo,
        .beginGraphCapture = MockCtx.beginGraphCapture,
        .endGraphCapture = MockCtx.endGraphCapture,
        .replayGraph = MockCtx.replayGraph,
    };
    var mock = MockCtx{};
    defer mock.allocs.deinit(allocator);
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &vt };

    const inter: u32 = 4;
    const hidden: u32 = 32;
    const n_exp: u32 = 4;
    const n_layers: u32 = 2;
    const w13_q_b: usize = inter * (hidden / 2); // 64
    const w13_sc_b: usize = inter * (hidden / 32); // 4
    const w2_q_b: usize = hidden * (inter / 2); // 64
    const w2_sc_b: usize = hidden * 1; // 32 (note inter/32=0 for inter=4 so use hidden=32, inter=32!)
    _ = w13_q_b;
    _ = w13_sc_b;
    _ = w2_q_b;
    _ = w2_sc_b;

    const r_inter: u32 = 32;
    const r_hidden: u32 = 32;
    const q13_b: usize = r_inter * (r_hidden / 2); // 512
    const sc13_b: usize = r_inter * (r_hidden / 32); // 32
    const q2_b: usize = r_hidden * (r_inter / 2); // 512
    const sc2_b: usize = r_hidden * (r_inter / 32); // 32
    const exp_bytes = q13_b * 2 + sc13_b * 2 + q2_b + sc2_b;
    const shard_bytes = try allocator.alloc(u8, n_layers * n_exp * exp_bytes);
    defer allocator.free(shard_bytes);
    for (0..n_layers) |li| {
        for (0..n_exp) |ei| {
            const base = (li * n_exp + ei) * exp_bytes;
            const tag: u8 = @intCast(0x20 + li * 16 + ei);
            @memset(shard_bytes[base .. base + exp_bytes], tag);
            shard_bytes[base] = @intCast(li * 10 + ei);
        }
    }
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "experts.bin", .data = shard_bytes });
    const abs_path = try std.fs.path.resolve(allocator, &.{ ".zig-cache/tmp", &tmp.sub_path, "experts.bin" });
    defer allocator.free(abs_path);

    var pool = try MxfpNvmeExpertPool.init(allocator, dev, .host_pinned, n_layers, n_exp, r_inter, r_hidden, true, 4);
    defer pool.deinit();

    for (0..n_layers) |li| {
        for (0..n_exp) |ei| {
            const base: u64 = (li * n_exp + ei) * exp_bytes;
            var l1q = SafetensorsDir.TensorLocation{ .shard_path = try allocator.dupe(u8, abs_path), .file_offset = base, .byte_len = q13_b, .dtype = .i8, .ndim = 2, .shape = .{ r_inter, r_hidden / 2, 0, 0, 0, 0, 0, 0 } };
            defer l1q.deinit(allocator);
            var l1s = SafetensorsDir.TensorLocation{ .shard_path = try allocator.dupe(u8, abs_path), .file_offset = base + q13_b, .byte_len = sc13_b, .dtype = .f8_e8m0, .ndim = 2, .shape = .{ r_inter, r_hidden / 32, 0, 0, 0, 0, 0, 0 } };
            defer l1s.deinit(allocator);
            var l3q = SafetensorsDir.TensorLocation{ .shard_path = try allocator.dupe(u8, abs_path), .file_offset = base + q13_b + sc13_b, .byte_len = q13_b, .dtype = .i8, .ndim = 2, .shape = .{ r_inter, r_hidden / 2, 0, 0, 0, 0, 0, 0 } };
            defer l3q.deinit(allocator);
            var l3s = SafetensorsDir.TensorLocation{ .shard_path = try allocator.dupe(u8, abs_path), .file_offset = base + 2 * q13_b + sc13_b, .byte_len = sc13_b, .dtype = .f8_e8m0, .ndim = 2, .shape = .{ r_inter, r_hidden / 32, 0, 0, 0, 0, 0, 0 } };
            defer l3s.deinit(allocator);
            var l2q = SafetensorsDir.TensorLocation{ .shard_path = try allocator.dupe(u8, abs_path), .file_offset = base + 2 * q13_b + 2 * sc13_b, .byte_len = q2_b, .dtype = .i8, .ndim = 2, .shape = .{ r_hidden, r_inter / 2, 0, 0, 0, 0, 0, 0 } };
            defer l2q.deinit(allocator);
            var l2s = SafetensorsDir.TensorLocation{ .shard_path = try allocator.dupe(u8, abs_path), .file_offset = base + 2 * q13_b + 2 * sc13_b + q2_b, .byte_len = sc2_b, .dtype = .f8_e8m0, .ndim = 2, .shape = .{ r_hidden, r_inter / 32, 0, 0, 0, 0, 0, 0 } };
            defer l2s.deinit(allocator);
            try pool.registerExpertLoc(@intCast(li), @intCast(ei), &l1q, &l1s, &l3q, &l3s, &l2q, &l2s);
        }
    }

    var mapped: [6]i32 = undefined;
    // Batch 0 on layer 0: all 4 experts miss -> fill all 4 pool slots without intra-batch eviction.
    try pool.prepareBatchSlots(0, &.{ 0, 1, 2, 3, 1, 0 }, &mapped);
    try std.testing.expectEqual(@as(u64, 4), pool.misses);
    try std.testing.expectEqual(mapped[1], mapped[4]);
    try std.testing.expectEqual(mapped[0], mapped[5]);
    const hp = pool.arena.buf.host_ptr.?;
    for (0..4) |ei| {
        const s: usize = @intCast(mapped[ei]);
        try std.testing.expectEqual(@as(u8, @intCast(ei)), hp[pool.w1_q_s.offset + s * q13_b]);
        try std.testing.expectEqual(@as(u8, @intCast(0x20 + ei)), hp[pool.w2_sc_s.offset + s * sc2_b + 1]);
    }
    // Repeat layer 0: 100% cache hit.
    try pool.prepareBatchSlots(0, &.{ 3, 2, 1, 0, 0, 2 }, &mapped);
    try std.testing.expectEqual(@as(u64, 4), pool.misses);
    try std.testing.expectEqual(@as(u64, 4), pool.hits);
    // Layer 1 misses all 4 experts -> evicts layer 0 cleanly and verifies new slice contents.
    try pool.prepareBatchSlots(1, &.{ 0, 1, 2, 3, 2, 3 }, &mapped);
    try std.testing.expectEqual(@as(u64, 8), pool.misses);
    for (0..4) |ei| {
        const s: usize = @intCast(mapped[ei]);
        try std.testing.expectEqual(@as(u8, @intCast(10 + ei)), hp[pool.w1_q_s.offset + s * q13_b]);
        try std.testing.expectEqual(@as(u8, @intCast(0x30 + ei)), hp[pool.w2_sc_s.offset + s * sc2_b + 1]);
    }
}

test "bf16BytesFitFp16 detects overflow, Inf/NaN, and subnormal underflow + grouped propagation" {
    const safe = [_]u8{ 0x00, 0x00, 0x80, 0x33, 0x80, 0x3f, 0x7f, 0x47, 0x7f, 0xc7 }; // 0, 2^-24, 1.0, +65280, -65280
    try std.testing.expect(bf16BytesFitFp16(&safe));
    const over = [_]u8{ 0x80, 0x3f, 0x80, 0x47 }; // 1.0, 65536.0
    try std.testing.expect(!bf16BytesFitFp16(&over));
    const tiny = [_]u8{ 0x80, 0x3f, 0x80, 0x32 }; // 1.0, 2^-26 (narrows to zero in FP16)
    try std.testing.expect(!bf16BytesFitFp16(&tiny));
    const inf_val = [_]u8{ 0x80, 0x7f }; // +Inf
    try std.testing.expect(!bf16BytesFitFp16(&inf_val));

    const parent_dense = DenseFloatMatrixGpu{
        .va = 0x1000,
        .n_rows = 128,
        .k_cols = 64,
        .is_bf16 = true,
        .fp16_range_safe = bf16BytesFitFp16(&tiny),
    };
    const grp = sliceDenseWoAGroup(parent_dense, 1, 64, 64);
    try std.testing.expect(!grp.dense.fp16_range_safe);
    try std.testing.expectEqual(@as(u64, 0x1000 + 64 * 64 * 2), grp.dense.va);
}

test "isMxfp8WeightTensor classifies U8 MXFP8 vs packed MXFP4 accurately" {
    // U8 under mxfp8 checkpoint -> MXFP8 even with [N, K/32]
    try std.testing.expect(mtp_mod.isMxfp8WeightTensor(.u8, 64, 128, 64, 4, .mxfp8));
    // U8 under mixed mxfp4_mxfp8 with [N, K/32] -> MXFP8
    try std.testing.expect(mtp_mod.isMxfp8WeightTensor(.u8, 64, 128, 64, 4, .mxfp4_mxfp8));
    // U8 under mixed mxfp4_mxfp8 with [N, (2*raw_cols)/32 = raw_cols/16] -> MXFP4
    try std.testing.expect(!mtp_mod.isMxfp8WeightTensor(.u8, 64, 64, 64, 4, .mxfp4_mxfp8));
    // U8 under mxfp4 checkpoint -> MXFP4
    try std.testing.expect(!mtp_mod.isMxfp8WeightTensor(.u8, 64, 64, 64, 4, .mxfp4));
    // f8_e4m3 always MXFP8, i8 always MXFP4
    try std.testing.expect(mtp_mod.isMxfp8WeightTensor(.f8_e4m3, 64, 128, 64, 4, .mxfp4_mxfp8));
    try std.testing.expect(!mtp_mod.isMxfp8WeightTensor(.i8, 64, 64, 64, 4, .mxfp4_mxfp8));
}
