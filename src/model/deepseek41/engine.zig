//! DeepSeek-V4.1-Flash continuous-batching `EngineBackend` for Metal / ROCm.
//!
//! Uses resident per-layer `VramArena` weights (`DeepSeek41Weights`), a shared
//! scratch `Runner`, and per-slot `KvState` (SWA-128 window + compressed
//! `main_kv`/`index_k` cache). Supports greedy on-GPU argmax and host
//! temperature/top-k/top-p sampling, plus exact continuation prefix reuse.

const std = @import("std");
const ds41_cfg = @import("config.zig");
const abi = @import("abi");
const util = @import("util");
const kv_pager = @import("../../mem/kv_pager.zig");
const hal = @import("../../hal/hal.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const model_config = @import("../../loader/model_config.zig");
const spec = @import("../../spec/spec.zig");
const mtp_core = @import("../../spec/mtp_core.zig");
const backend_mod = @import("../backend.zig");
const glp_runtime = @import("../glp_runtime.zig");
const spotlight_head_mod = @import("../spotlight_head.zig");
const api = @import("../../server/openai_anthropic.zig");
const mm = @import("../../server/multimodal_decode.zig");
const engram_mod = @import("engram.zig");
const mla_kvstream = @import("mla_kvstream.zig");
const mtp_mod = @import("mtp.zig");
const ds41_weights = @import("weights.zig");
const expert_profile_mod = @import("../../sched/expert_profile.zig");
const ds41_runner = @import("runner.zig");
const qsa_kvstream = @import("../qwen4/qsa_kvstream.zig");

const SPOTLIGHT_MLA_KV_FP16: u32 = 0;
const SPOTLIGHT_MLA_KV_INT8_G32: u32 = 1;

pub const DEFAULT_PREFIX_SNAPSHOT_MIN_TOKENS: usize = 256;
pub const DEFAULT_PREFIX_CHECKPOINT_INTERVAL: usize = 4096;
pub const DEFAULT_HOST_PREFIX_CACHE_CAP_BYTES: u64 = 16 * 1024 * 1024 * 1024;
pub const DEFAULT_HOST_PREFIX_CACHE_RESERVE_BYTES: u64 = 32 * 1024 * 1024 * 1024;
pub const MAX_PENDING_PREFIX_CHECKPOINTS: usize = 64;

pub const MIXED_PREFILL_TARGET_MS: f64 = 150.0;
pub const MIXED_PREFILL_MIN_CHUNK: u32 = 128;
pub const MIXED_PREFILL_MAX_CHUNK: u32 = 512;
pub const MIXED_PREFILL_CHUNK_ALIGN: u32 = 64;

pub const max_batch_slots: usize = 64;

pub fn maxBatchSlotsFor(
    target_spec: arch_spec.ArchSpec,
    mc: *const model_config.ModelConfig,
    active_elem_bytes: ?u32,
    vram_ring_budget_bytes: u64,
) usize {
    return @min(max_batch_slots, mla_kvstream.deriveMaxBatchSlots(target_spec, mc, active_elem_bytes, vram_ring_budget_bytes));
}

pub const EngineConfig = struct {
    max_seq_len: u32 = 262_144,
    max_chunk: u32 = 2048,
    prefill_span: u32 = 0,
    max_active_seqs: usize = 4,
    prefill_nax_min_m: u32 = 16,
    nax_row_chunk: u32 = 5120,
    allow_no_engram: bool = false,
    moe_offload_pct: ?u8 = null,
    tokenizer_path: ?[]const u8 = null,
    speculator_mode: spec.SpeculatorMode = .auto,
    mtp_model_path: ?[]const u8 = null,
    mtp_steps: spec.MtpStepsMode = .auto,
    served_model_name: []const u8 = "deepseek41",
    host_embed: bool = false,
    moe_offload_vram_mb: usize = 0,
    moe_offload_ram_mb: usize = 0,
    moe_offload_disk_path: ?[]const u8 = null,
    fitq2_stage_prefill: bool = false,
    kv_resident_tokens: u32 = 0,
    kv_i8: bool = false,
    kv_mode: kv_pager.KvCacheMode = .fp16,
    enforce_zero_eager_decode: bool = false,
    spotlight_head_path: ?[]const u8 = null,
    steer_file: ?[]const u8 = null,
    steer_alpha: ?f32 = null,
    steer_layers: ?[]const u8 = null,
    steer_allow_hook_mismatch: bool = false,
    steer_vram_bytes: usize = 0,
    capture_resid_dir: ?[]const u8 = null,
    expert_profile: ?[]const u8 = null,
    expert_profile_save: ?[]const u8 = null,
    host_prefix_cache_max_bytes: usize = 0, // 0 = auto from Linux MemAvailable (capped at 16 GiB)
    approx_prefill: bool = false, // Opt-in LOSSY layer-skipping prompt prefix (--approx-prefill)
};

pub fn autoHostPrefixCacheBudgetBytes(mem_avail: ?u64) usize {
    const avail = mem_avail orelse return 0;
    if (avail <= DEFAULT_HOST_PREFIX_CACHE_RESERVE_BYTES) return 0;
    const usable = (avail - DEFAULT_HOST_PREFIX_CACHE_RESERVE_BYTES) / 4;
    const capped = @min(usable, DEFAULT_HOST_PREFIX_CACHE_CAP_BYTES);
    if (capped < 256 * 1024 * 1024) return 0;
    return std.math.cast(usize, capped) orelse std.math.cast(usize, DEFAULT_HOST_PREFIX_CACHE_CAP_BYTES) orelse 0;
}

pub fn parseCgroupAvailable(limit_raw: []const u8, current_raw: []const u8) ?u64 {
    const lim_s = std.mem.trim(u8, limit_raw, " \t\r\n");
    if (std.mem.eql(u8, lim_s, "max")) return std.math.maxInt(u64);
    const lim = std.fmt.parseInt(u64, lim_s, 10) catch return null;
    if (lim >= (@as(u64, 1) << 60)) return std.math.maxInt(u64);
    const cur_s = std.mem.trim(u8, current_raw, " \t\r\n");
    const cur = std.fmt.parseInt(u64, cur_s, 10) catch return null;
    return lim -| cur;
}

pub fn readLinuxCgroupFile(path_z: [*:0]const u8, out: []u8) ?[]const u8 {
    if (comptime @import("builtin").os.tag != .linux) return null;
    const rc = std.os.linux.open(path_z, .{ .ACCMODE = .RDONLY }, 0);
    const s_rc: isize = @bitCast(rc);
    if (s_rc < 0) return null;
    const fd: std.os.linux.fd_t = @intCast(s_rc);
    defer _ = std.os.linux.close(fd);
    const r_rc = std.os.linux.read(fd, out.ptr, out.len);
    const r_s: isize = @bitCast(r_rc);
    if (r_s <= 0) return null;
    return out[0..@intCast(r_s)];
}

pub fn readEffectiveLinuxMemAvailableBytes() ?u64 {
    const host_avail = qsa_kvstream.readLinuxMemAvailableBytes() orelse return null;
    if (comptime @import("builtin").os.tag != .linux) return host_avail;
    var cg_buf: [1024]u8 = undefined;
    const cg_txt = readLinuxCgroupFile("/proc/self/cgroup", &cg_buf) orelse return host_avail;
    var v2_rel: ?[]const u8 = null;
    var v1_rel: ?[]const u8 = null;
    var lines = std.mem.splitScalar(u8, cg_txt, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "0::")) {
            v2_rel = std.mem.trim(u8, line["0::".len..], " \t\r");
        } else if (std.mem.indexOf(u8, line, ":memory:")) |idx| {
            v1_rel = std.mem.trim(u8, line[idx + ":memory:".len ..], " \t\r");
        }
    }
    const base_prefix: []const u8 = if (v2_rel != null) "/sys/fs/cgroup" else if (v1_rel != null) "/sys/fs/cgroup/memory" else return host_avail;
    const rel_raw: []const u8 = v2_rel orelse v1_rel.?;
    const lim_name: []const u8 = if (v2_rel != null) "/memory.max" else "/memory.limit_in_bytes";
    const cur_name: []const u8 = if (v2_rel != null) "/memory.current" else "/memory.usage_in_bytes";
    var cur_rel: []const u8 = rel_raw;
    var eff: u64 = host_avail;
    var path_lim_buf: [512]u8 = undefined;
    var path_cur_buf: [512]u8 = undefined;
    var lim_buf: [64]u8 = undefined;
    var cur_buf: [64]u8 = undefined;
    while (true) {
        const clean_rel = if (std.mem.eql(u8, cur_rel, "/")) "" else cur_rel;
        const lim_s = std.fmt.bufPrint(path_lim_buf[0 .. path_lim_buf.len - 1], "{s}{s}{s}", .{ base_prefix, clean_rel, lim_name }) catch return null;
        path_lim_buf[lim_s.len] = 0;
        const lim_path: [*:0]const u8 = @ptrCast(path_lim_buf[0..lim_s.len :0].ptr);
        const cur_s = std.fmt.bufPrint(path_cur_buf[0 .. path_cur_buf.len - 1], "{s}{s}{s}", .{ base_prefix, clean_rel, cur_name }) catch return null;
        path_cur_buf[cur_s.len] = 0;
        const cur_path: [*:0]const u8 = @ptrCast(path_cur_buf[0..cur_s.len :0].ptr);
        if (readLinuxCgroupFile(lim_path, &lim_buf)) |lim_txt| {
            const cur_txt = readLinuxCgroupFile(cur_path, &cur_buf) orelse return null;
            const cg_avail = parseCgroupAvailable(lim_txt, cur_txt) orelse return null;
            eff = @min(eff, cg_avail);
        }
        if (clean_rel.len == 0) break;
        if (std.mem.lastIndexOfScalar(u8, cur_rel, '/')) |slash| {
            cur_rel = if (slash == 0) "/" else cur_rel[0..slash];
        } else break;
    }
    return eff;
}

const WindowCheckpoint = struct {
    pos: usize = 0,
    n_ranks: usize = 0,
    n_owners: usize = 0,
    win_bytes: usize = 0,
    part_bytes: usize = 0,
    owner_has_partial: [16]bool = @splat(false),
    win_data: [abi.HIX2_TP_MAX_WORLD][]u8 = @splat(&.{}),
    part_kv_data: [abi.HIX2_TP_MAX_WORLD][16][]u8 = @splat(@splat(&.{})),
    part_gate_data: [abi.HIX2_TP_MAX_WORLD][16][]u8 = @splat(@splat(&.{})),
    total_bytes: usize = 0,

    fn deinit(self: *WindowCheckpoint, allocator: std.mem.Allocator) void {
        for (0..self.n_ranks) |ri| {
            if (self.win_data[ri].len > 0) allocator.free(self.win_data[ri]);
            for (0..self.n_owners) |oi| {
                if (self.part_kv_data[ri][oi].len > 0) allocator.free(self.part_kv_data[ri][oi]);
                if (self.part_gate_data[ri][oi].len > 0) allocator.free(self.part_gate_data[ri][oi]);
            }
        }
        self.* = .{};
    }

    fn estimateBytes(kv: *const ds41_runner.KvState) usize {
        const win_bytes: usize = @as(usize, kv.n_layers) * @as(usize, kv.window_cap) * @as(usize, kv.kv_stride_elems) * 2;
        const part_bytes: usize = @as(usize, 2) * @as(usize, kv.kv_stride_elems) * 2;
        const n_owners = @min(kv.n_owners, 16);
        var per_rank: usize = win_bytes;
        if (kv.n_ranks > 0) {
            const rkv0 = &kv.ranks[0];
            for (0..n_owners) |oi| {
                if (rkv0.owner_ratios[oi] > 1 and rkv0.partial_kv_vas[oi] != 0 and rkv0.partial_gate_vas[oi] != 0) {
                    per_rank +|= part_bytes *| 2;
                }
            }
        }
        return per_rank *| kv.n_ranks;
    }

    fn allocCopyD2H(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        rkv: *const ds41_runner.RankKvState,
        va: u64,
        nbytes: usize,
    ) ![]u8 {
        const buf = try allocator.alloc(u8, nbytes);
        errdefer allocator.free(buf);
        const off: usize = @intCast(va - rkv.arena.buf.va);
        try device.copyD2H(buf, rkv.arena.buf, off);
        return buf;
    }

    fn capture(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        kv: *const ds41_runner.KvState,
        pos: usize,
    ) !WindowCheckpoint {
        var ckpt: WindowCheckpoint = .{
            .pos = pos,
            .n_ranks = kv.n_ranks,
            .n_owners = @min(kv.n_owners, 16),
        };
        errdefer ckpt.deinit(allocator);
        const win_bytes_u64 = @as(u64, kv.n_layers) * @as(u64, kv.window_cap) * @as(u64, kv.kv_stride_elems) * 2;
        ckpt.win_bytes = std.math.cast(usize, win_bytes_u64) orelse return error.OutOfMemory;
        const part_bytes_u64 = @as(u64, 2) * @as(u64, kv.kv_stride_elems) * 2;
        ckpt.part_bytes = std.math.cast(usize, part_bytes_u64) orelse return error.OutOfMemory;
        for (0..ckpt.n_ranks) |ri| {
            const rkv = &kv.ranks[ri];
            if (ckpt.win_bytes > 0 and rkv.window_va != 0) {
                const buf = try allocCopyD2H(allocator, device, rkv, rkv.window_va, ckpt.win_bytes);
                ckpt.win_data[ri] = buf;
                ckpt.total_bytes += buf.len;
            }
            for (0..ckpt.n_owners) |oi| {
                if (rkv.owner_ratios[oi] > 1 and rkv.partial_kv_vas[oi] != 0 and rkv.partial_gate_vas[oi] != 0 and ckpt.part_bytes > 0) {
                    ckpt.owner_has_partial[oi] = true;
                    const pkv = try allocCopyD2H(allocator, device, rkv, rkv.partial_kv_vas[oi], ckpt.part_bytes);
                    ckpt.part_kv_data[ri][oi] = pkv;
                    ckpt.total_bytes += pkv.len;

                    const pg = try allocCopyD2H(allocator, device, rkv, rkv.partial_gate_vas[oi], ckpt.part_bytes);
                    ckpt.part_gate_data[ri][oi] = pg;
                    ckpt.total_bytes += pg.len;
                }
            }
        }
        return ckpt;
    }

    fn restore(
        self: *const WindowCheckpoint,
        device: hal.DeviceHAL,
        kv: *const ds41_runner.KvState,
    ) !void {
        if (kv.n_ranks != self.n_ranks) return error.InvalidArgs;
        for (0..self.n_ranks) |ri| {
            const rkv = &kv.ranks[ri];
            if (self.win_data[ri].len > 0 and rkv.window_va != 0) {
                const off: usize = @intCast(rkv.window_va - rkv.arena.buf.va);
                try device.copyH2D(rkv.arena.buf, off, self.win_data[ri]);
            }
            for (0..self.n_owners) |oi| {
                if (!self.owner_has_partial[oi]) continue;
                if (self.part_kv_data[ri][oi].len > 0 and rkv.partial_kv_vas[oi] != 0) {
                    const pkv_off: usize = @intCast(rkv.partial_kv_vas[oi] - rkv.arena.buf.va);
                    try device.copyH2D(rkv.arena.buf, pkv_off, self.part_kv_data[ri][oi]);
                }
                if (self.part_gate_data[ri][oi].len > 0 and rkv.partial_gate_vas[oi] != 0) {
                    const pg_off: usize = @intCast(rkv.partial_gate_vas[oi] - rkv.arena.buf.va);
                    try device.copyH2D(rkv.arena.buf, pg_off, self.part_gate_data[ri][oi]);
                }
            }
        }
    }
};

const HostPrefixSnapshot = struct {
    pos: usize = 0,
    tokens: []u32 = &.{},
    ngram_history: []i32 = &.{},
    steer_cache_salt: u128 = 0,
    prompt_cache_key_hash: ?u64 = null,
    last_used: u64 = 0,
    n_ranks: usize = 0,
    n_owners: usize = 0,
    owner_ratios: [16]u32 = @splat(1),
    main_kv_is_i8: bool = false,
    kv_mode: kv_pager.KvCacheMode = .fp16,
    main_kv_row_bytes: u32 = 1024,
    idx_stride_elems: u32 = 128,
    idx_sc_row_bytes: u32 = 4,
    main_kv_data: [abi.HIX2_TP_MAX_WORLD][16][]u8 = @splat(@splat(&.{})),
    main_kv_sink_data: [abi.HIX2_TP_MAX_WORLD][16][]u8 = @splat(@splat(&.{})),
    main_kv_i8_data: [abi.HIX2_TP_MAX_WORLD][16][]u8 = @splat(@splat(&.{})),
    main_kv_sc_data: [abi.HIX2_TP_MAX_WORLD][16][]u8 = @splat(@splat(&.{})),
    index_k_data: [abi.HIX2_TP_MAX_WORLD][16][]u8 = @splat(@splat(&.{})),
    index_k_i8_data: [abi.HIX2_TP_MAX_WORLD][16][]u8 = @splat(@splat(&.{})),
    index_k_sc_data: [abi.HIX2_TP_MAX_WORLD][16][]u8 = @splat(@splat(&.{})),
    head_win: WindowCheckpoint = .{},
    ckpts: std.ArrayList(WindowCheckpoint) = .empty,
    total_bytes: usize = 0,

    fn deinit(self: *HostPrefixSnapshot, allocator: std.mem.Allocator) void {
        if (self.tokens.len > 0) allocator.free(self.tokens);
        if (self.ngram_history.len > 0) allocator.free(self.ngram_history);
        for (0..self.n_ranks) |ri| {
            for (0..self.n_owners) |oi| {
                if (self.main_kv_data[ri][oi].len > 0) allocator.free(self.main_kv_data[ri][oi]);
                if (self.main_kv_sink_data[ri][oi].len > 0) allocator.free(self.main_kv_sink_data[ri][oi]);
                if (self.main_kv_i8_data[ri][oi].len > 0) allocator.free(self.main_kv_i8_data[ri][oi]);
                if (self.main_kv_sc_data[ri][oi].len > 0) allocator.free(self.main_kv_sc_data[ri][oi]);
                if (self.index_k_data[ri][oi].len > 0) allocator.free(self.index_k_data[ri][oi]);
                if (self.index_k_i8_data[ri][oi].len > 0) allocator.free(self.index_k_i8_data[ri][oi]);
                if (self.index_k_sc_data[ri][oi].len > 0) allocator.free(self.index_k_sc_data[ri][oi]);
            }
        }
        self.head_win.deinit(allocator);
        for (self.ckpts.items) |*ck| ck.deinit(allocator);
        self.ckpts.deinit(allocator);
        self.* = .{};
    }

    fn estimateBytes(kv: *const ds41_runner.KvState, pos: usize, ngram_hist_len: usize) usize {
        const n_owners = @min(kv.n_owners, 16);
        const idx_sc_rb: usize = if (kv.is_metal) 2 else 4;
        const kv_sc_rb: usize = @as(usize, kv.kv_stride_elems / 32) * 2;
        var tot: usize = pos *| @sizeOf(u32);
        tot +|= @min(pos, ngram_hist_len) *| @sizeOf(i32);
        tot +|= WindowCheckpoint.estimateBytes(kv);
        for (0..kv.n_ranks) |ri| {
            const rkv = &kv.ranks[ri];
            for (0..n_owners) |oi| {
                const ratio: usize = @max(rkv.owner_ratios[oi], 1);
                const n_rows: usize = pos / ratio;
                if (n_rows == 0) continue;
                if (rkv.main_kv_vas[oi] != 0) tot +|= n_rows *| @as(usize, rkv.main_kv_row_bytes);
                if (rkv.main_kv_i8_vas[oi] != 0) tot +|= n_rows *| @as(usize, kv.kv_stride_elems);
                if (rkv.main_kv_sc_vas[oi] != 0) tot +|= n_rows *| kv_sc_rb;
                if (rkv.index_k_vas[oi] != 0) tot +|= n_rows *| @as(usize, kv.idx_stride_elems) *| 2;
                if (rkv.index_k_i8_vas[oi] != 0) tot +|= n_rows *| @as(usize, kv.idx_stride_elems);
                if (rkv.index_k_sc_vas[oi] != 0) tot +|= n_rows *| idx_sc_rb;
            }
        }
        return tot;
    }

    fn captureFromSlot(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        kv: *const ds41_runner.KvState,
        tokens: []const u32,
        ngram_hist: []const i32,
        steer_cache_salt: u128,
        prompt_cache_key_hash: ?u64,
        last_used: u64,
        pending_ckpts: *std.ArrayList(WindowCheckpoint),
    ) !HostPrefixSnapshot {
        const pos = tokens.len;
        const n_owners = @min(kv.n_owners, 16);
        const idx_sc_rb: u32 = if (kv.is_metal) 2 else 4;
        var snap: HostPrefixSnapshot = .{
            .pos = pos,
            .steer_cache_salt = steer_cache_salt,
            .prompt_cache_key_hash = prompt_cache_key_hash,
            .last_used = last_used,
            .n_ranks = kv.n_ranks,
            .n_owners = n_owners,
            .owner_ratios = kv.owner_ratios,
            .main_kv_is_i8 = kv.main_kv_is_i8,
            .kv_mode = kv.kv_mode,
            .main_kv_row_bytes = kv.main_kv_row_bytes,
            .idx_stride_elems = kv.idx_stride_elems,
            .idx_sc_row_bytes = idx_sc_rb,
        };
        errdefer snap.deinit(allocator);

        snap.tokens = try allocator.dupe(u32, tokens);
        snap.total_bytes += snap.tokens.len * @sizeOf(u32);
        const ng_len = @min(pos, ngram_hist.len);
        if (ng_len > 0) {
            snap.ngram_history = try allocator.dupe(i32, ngram_hist[0..ng_len]);
            snap.total_bytes += snap.ngram_history.len * @sizeOf(i32);
        }

        snap.head_win = try WindowCheckpoint.capture(allocator, device, kv, pos);
        snap.total_bytes += snap.head_win.total_bytes;

        const kv_sc_rb: usize = @as(usize, kv.kv_stride_elems / 32) * 2;
        for (0..kv.n_ranks) |ri| {
            const rkv = &kv.ranks[ri];
            for (0..n_owners) |oi| {
                const ratio: usize = @max(rkv.owner_ratios[oi], 1);
                const n_rows: usize = pos / ratio;
                if (n_rows == 0) continue;

                const main_bytes = n_rows * @as(usize, rkv.main_kv_row_bytes);
                if (rkv.main_kv_vas[oi] != 0 and main_bytes > 0) {
                    const b = try WindowCheckpoint.allocCopyD2H(allocator, device, rkv, rkv.main_kv_vas[oi], main_bytes);
                    snap.main_kv_data[ri][oi] = b;
                    snap.total_bytes += b.len;
                }
                const sink_rows = @min(n_rows, ds41_runner.RKV_SINK_ROWS);
                const sink_bytes = sink_rows * @as(usize, kv.kv_stride_elems) * 2;
                if (rkv.main_kv_sink_vas[oi] != 0 and sink_bytes > 0) {
                    const b = try WindowCheckpoint.allocCopyD2H(allocator, device, rkv, rkv.main_kv_sink_vas[oi], sink_bytes);
                    snap.main_kv_sink_data[ri][oi] = b;
                    snap.total_bytes += b.len;
                }
                const main_i8_bytes = n_rows * @as(usize, kv.kv_stride_elems);
                if (rkv.main_kv_i8_vas[oi] != 0 and main_i8_bytes > 0) {
                    const b = try WindowCheckpoint.allocCopyD2H(allocator, device, rkv, rkv.main_kv_i8_vas[oi], main_i8_bytes);
                    snap.main_kv_i8_data[ri][oi] = b;
                    snap.total_bytes += b.len;
                }
                const main_sc_bytes = n_rows * kv_sc_rb;
                if (rkv.main_kv_sc_vas[oi] != 0 and main_sc_bytes > 0) {
                    const b = try WindowCheckpoint.allocCopyD2H(allocator, device, rkv, rkv.main_kv_sc_vas[oi], main_sc_bytes);
                    snap.main_kv_sc_data[ri][oi] = b;
                    snap.total_bytes += b.len;
                }
                const idx_bytes = n_rows * @as(usize, kv.idx_stride_elems) * 2;
                if (rkv.index_k_vas[oi] != 0 and idx_bytes > 0) {
                    const b = try WindowCheckpoint.allocCopyD2H(allocator, device, rkv, rkv.index_k_vas[oi], idx_bytes);
                    snap.index_k_data[ri][oi] = b;
                    snap.total_bytes += b.len;
                }
                const idx_i8_bytes = n_rows * @as(usize, kv.idx_stride_elems);
                if (rkv.index_k_i8_vas[oi] != 0 and idx_i8_bytes > 0) {
                    const b = try WindowCheckpoint.allocCopyD2H(allocator, device, rkv, rkv.index_k_i8_vas[oi], idx_i8_bytes);
                    snap.index_k_i8_data[ri][oi] = b;
                    snap.total_bytes += b.len;
                }
                const idx_sc_bytes = n_rows * @as(usize, idx_sc_rb);
                if (rkv.index_k_sc_vas[oi] != 0 and idx_sc_bytes > 0) {
                    const b = try WindowCheckpoint.allocCopyD2H(allocator, device, rkv, rkv.index_k_sc_vas[oi], idx_sc_bytes);
                    snap.index_k_sc_data[ri][oi] = b;
                    snap.total_bytes += b.len;
                }
            }
        }

        // Pre-reserve before transferring ownership so an allocation failure leaves
        // `pending_ckpts` completely intact without double-freeing transferred buffers.
        try snap.ckpts.ensureTotalCapacity(allocator, pending_ckpts.items.len);
        for (pending_ckpts.items) |*ck| {
            if (ck.pos > 0 and ck.pos < pos and ck.n_ranks == kv.n_ranks) {
                snap.total_bytes += ck.total_bytes;
                snap.ckpts.appendAssumeCapacity(ck.*);
            } else {
                ck.deinit(allocator);
            }
        }
        pending_ckpts.clearRetainingCapacity();
        return snap;
    }

    fn restoreIntoSlot(
        self: *const HostPrefixSnapshot,
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        kv: *const ds41_runner.KvState,
        ngram: *engram_mod.NgramHashState,
        ckpt_idx: ?usize,
    ) !usize {
        if (kv.n_ranks != self.n_ranks or kv.main_kv_is_i8 != self.main_kv_is_i8 or
            kv.kv_mode != self.kv_mode or
            kv.main_kv_row_bytes != self.main_kv_row_bytes or kv.idx_stride_elems != self.idx_stride_elems)
        {
            return error.InvalidArgs;
        }
        const win_src: *const WindowCheckpoint = if (ckpt_idx) |ci| &self.ckpts.items[ci] else &self.head_win;
        const hit_pos = win_src.pos;
        const kv_sc_rb: usize = @as(usize, kv.kv_stride_elems / 32) * 2;
        for (0..self.n_ranks) |ri| {
            const rkv = &kv.ranks[ri];
            for (0..self.n_owners) |oi| {
                const ratio: usize = @max(self.owner_ratios[oi], 1);
                const n_rows: usize = hit_pos / ratio;
                if (n_rows == 0) continue;

                const main_bytes = n_rows * @as(usize, self.main_kv_row_bytes);
                if (self.main_kv_data[ri][oi].len >= main_bytes and rkv.main_kv_vas[oi] != 0) {
                    const off: usize = @intCast(rkv.main_kv_vas[oi] - rkv.arena.buf.va);
                    try device.copyH2D(rkv.arena.buf, off, self.main_kv_data[ri][oi][0..main_bytes]);
                }
                const sink_rows = @min(n_rows, ds41_runner.RKV_SINK_ROWS);
                const sink_bytes = sink_rows * @as(usize, kv.kv_stride_elems) * 2;
                if (self.main_kv_sink_data[ri][oi].len >= sink_bytes and rkv.main_kv_sink_vas[oi] != 0) {
                    const off: usize = @intCast(rkv.main_kv_sink_vas[oi] - rkv.arena.buf.va);
                    try device.copyH2D(rkv.arena.buf, off, self.main_kv_sink_data[ri][oi][0..sink_bytes]);
                }
                const main_i8_bytes = n_rows * @as(usize, kv.kv_stride_elems);
                if (self.main_kv_i8_data[ri][oi].len >= main_i8_bytes and rkv.main_kv_i8_vas[oi] != 0) {
                    const off: usize = @intCast(rkv.main_kv_i8_vas[oi] - rkv.arena.buf.va);
                    try device.copyH2D(rkv.arena.buf, off, self.main_kv_i8_data[ri][oi][0..main_i8_bytes]);
                }
                const main_sc_bytes = n_rows * kv_sc_rb;
                if (self.main_kv_sc_data[ri][oi].len >= main_sc_bytes and rkv.main_kv_sc_vas[oi] != 0) {
                    const off: usize = @intCast(rkv.main_kv_sc_vas[oi] - rkv.arena.buf.va);
                    try device.copyH2D(rkv.arena.buf, off, self.main_kv_sc_data[ri][oi][0..main_sc_bytes]);
                }
                const idx_bytes = n_rows * @as(usize, self.idx_stride_elems) * 2;
                if (self.index_k_data[ri][oi].len >= idx_bytes and rkv.index_k_vas[oi] != 0) {
                    const off: usize = @intCast(rkv.index_k_vas[oi] - rkv.arena.buf.va);
                    try device.copyH2D(rkv.arena.buf, off, self.index_k_data[ri][oi][0..idx_bytes]);
                }
                const idx_i8_bytes = n_rows * @as(usize, self.idx_stride_elems);
                if (self.index_k_i8_data[ri][oi].len >= idx_i8_bytes and rkv.index_k_i8_vas[oi] != 0) {
                    const off: usize = @intCast(rkv.index_k_i8_vas[oi] - rkv.arena.buf.va);
                    try device.copyH2D(rkv.arena.buf, off, self.index_k_i8_data[ri][oi][0..idx_i8_bytes]);
                }
                const idx_sc_bytes = n_rows * @as(usize, self.idx_sc_row_bytes);
                if (self.index_k_sc_data[ri][oi].len >= idx_sc_bytes and rkv.index_k_sc_vas[oi] != 0) {
                    const off: usize = @intCast(rkv.index_k_sc_vas[oi] - rkv.arena.buf.va);
                    try device.copyH2D(rkv.arena.buf, off, self.index_k_sc_data[ri][oi][0..idx_sc_bytes]);
                }
            }
        }
        try win_src.restore(device, kv);
        ngram.history.clearRetainingCapacity();
        const ng_len = @min(hit_pos, self.ngram_history.len);
        if (ng_len > 0) {
            try ngram.history.appendSlice(allocator, self.ngram_history[0..ng_len]);
        }
        return hit_pos;
    }
};

const HostPrefixMatch = struct {
    entry_idx: usize,
    ckpt_idx: ?usize,
    hit_len: usize,
    key_match: bool,
    last_used: u64,
};

const HostPrefixCache = struct {
    entries: std.ArrayList(HostPrefixSnapshot) = .empty,
    used_bytes: usize = 0,
    pending_ckpt_bytes: usize = 0,
    max_bytes: usize = 0,
    min_tokens: usize = DEFAULT_PREFIX_SNAPSHOT_MIN_TOKENS,
    ckpt_interval: usize = DEFAULT_PREFIX_CHECKPOINT_INTERVAL,

    fn deinit(self: *HostPrefixCache, allocator: std.mem.Allocator) void {
        self.clear(allocator);
        self.entries.deinit(allocator);
    }

    fn clear(self: *HostPrefixCache, allocator: std.mem.Allocator) void {
        for (self.entries.items) |*e| e.deinit(allocator);
        self.entries.clearRetainingCapacity();
        self.used_bytes = 0;
    }

    fn hasExact(self: *const HostPrefixCache, tokens: []const u32, salt: u128) bool {
        for (self.entries.items) |*e| {
            if (e.steer_cache_salt == salt and e.pos == tokens.len and std.mem.eql(u32, e.tokens, tokens)) return true;
        }
        return false;
    }

    fn findBestMatch(
        self: *const HostPrefixCache,
        prompt: []const u32,
        salt: u128,
        key_hash: ?u64,
    ) ?HostPrefixMatch {
        if (prompt.len <= 1 or self.entries.items.len == 0) return null;
        const max_usable = prompt.len - 1;
        var best: ?HostPrefixMatch = null;
        for (self.entries.items, 0..) |*e, ei| {
            if (e.steer_cache_salt != salt) continue;
            const cp = DeepSeek41Engine.commonPrefix(e.tokens, prompt);
            if (cp == 0) continue;
            const usable_cp = @min(cp, max_usable);
            const km = (key_hash != null and e.prompt_cache_key_hash != null and key_hash.? == e.prompt_cache_key_hash.?);

            var cand_len: usize = 0;
            var cand_ck: ?usize = null;
            if (e.pos <= max_usable and cp == e.pos) {
                cand_len = e.pos;
                cand_ck = null;
            } else {
                for (e.ckpts.items, 0..) |*ck, ci| {
                    if (ck.pos > 0 and ck.pos <= usable_cp and ck.pos > cand_len) {
                        cand_len = ck.pos;
                        cand_ck = ci;
                    }
                }
            }
            if (cand_len == 0) continue;
            const cand: HostPrefixMatch = .{
                .entry_idx = ei,
                .ckpt_idx = cand_ck,
                .hit_len = cand_len,
                .key_match = km,
                .last_used = e.last_used,
            };
            if (best == null or
                cand.hit_len > best.?.hit_len or
                (cand.hit_len == best.?.hit_len and cand.key_match and !best.?.key_match) or
                (cand.hit_len == best.?.hit_len and cand.key_match == best.?.key_match and cand.last_used > best.?.last_used))
            {
                best = cand;
            }
        }
        return best;
    }

    fn evictOneLru(self: *HostPrefixCache, allocator: std.mem.Allocator, pinned_idx: ?*usize) bool {
        var victim: ?usize = null;
        var best_lru: u64 = std.math.maxInt(u64);
        for (self.entries.items, 0..) |*e, ei| {
            if (pinned_idx) |pi| {
                if (ei == pi.*) continue;
            }
            if (e.last_used < best_lru) {
                best_lru = e.last_used;
                victim = ei;
            }
        }
        const vi = victim orelse return false;
        self.used_bytes -= self.entries.items[vi].total_bytes;
        self.entries.items[vi].deinit(allocator);
        _ = self.entries.orderedRemove(vi);
        if (pinned_idx) |pi| {
            if (vi < pi.*) pi.* -= 1;
        }
        return true;
    }

    fn reservePendingCheckpointBytes(
        self: *HostPrefixCache,
        allocator: std.mem.Allocator,
        est_bytes: usize,
        slot_pending: *std.ArrayList(WindowCheckpoint),
    ) bool {
        if (self.max_bytes == 0 or est_bytes == 0 or est_bytes > self.max_bytes) return false;
        while (self.used_bytes +| self.pending_ckpt_bytes +| est_bytes > self.max_bytes) {
            if (self.evictOneLru(allocator, null)) continue;
            if (slot_pending.items.len > 0) {
                var old = slot_pending.orderedRemove(0);
                self.pending_ckpt_bytes -|= old.total_bytes;
                old.deinit(allocator);
                continue;
            }
            return false;
        }
        return true;
    }

    fn insert(
        self: *HostPrefixCache,
        allocator: std.mem.Allocator,
        snap_in: HostPrefixSnapshot,
        pinned_idx: ?*usize,
    ) !void {
        var snap = snap_in;
        if (self.max_bytes == 0 or snap.total_bytes > self.max_bytes) {
            snap.deinit(allocator);
            return;
        }
        for (self.entries.items) |*e| {
            if (e.steer_cache_salt == snap.steer_cache_salt and e.pos == snap.pos and std.mem.eql(u32, e.tokens, snap.tokens)) {
                e.last_used = @max(e.last_used, snap.last_used);
                if (snap.prompt_cache_key_hash != null) e.prompt_cache_key_hash = snap.prompt_cache_key_hash;
                if (snap.ckpts.items.len > e.ckpts.items.len) {
                    const old_used = e.total_bytes;
                    for (e.ckpts.items) |*ck| {
                        e.total_bytes -= ck.total_bytes;
                        ck.deinit(allocator);
                    }
                    e.ckpts.clearRetainingCapacity();
                    for (snap.ckpts.items) |ck| {
                        if (self.used_bytes - old_used +| self.pending_ckpt_bytes +| e.total_bytes +| ck.total_bytes > self.max_bytes) {
                            var tmp = ck;
                            tmp.deinit(allocator);
                            continue;
                        }
                        e.total_bytes += ck.total_bytes;
                        e.ckpts.append(allocator, ck) catch {
                            e.total_bytes -= ck.total_bytes;
                            var tmp = ck;
                            tmp.deinit(allocator);
                            break;
                        };
                    }
                    snap.ckpts.clearRetainingCapacity();
                    self.used_bytes = self.used_bytes - old_used + e.total_bytes;
                }
                snap.deinit(allocator);
                return;
            }
        }
        while (self.used_bytes +| self.pending_ckpt_bytes +| snap.total_bytes > self.max_bytes and self.entries.items.len > 0) {
            if (!self.evictOneLru(allocator, pinned_idx)) break;
        }
        if (self.used_bytes +| self.pending_ckpt_bytes +| snap.total_bytes > self.max_bytes) {
            snap.deinit(allocator);
            return;
        }
        self.entries.append(allocator, snap) catch |err| {
            snap.deinit(allocator);
            return err;
        };
        self.used_bytes += snap.total_bytes;
    }
};

pub const SpotlightMlaKernels = struct {
    lse_f16: hal.KernelDesc,
    accum_f16: hal.KernelDesc,
};

comptime {
    if (@sizeOf(abi.Hix2Ds41SpotlightMlaArgs) != 160) {
        @compileError("Hix2Ds41SpotlightMlaArgs size mismatch with abi/deepseek41/hix2_dsv41_spotlight_mla_abi.h");
    }
}

pub fn loadSpotlightMlaKernelsForDev(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
) !SpotlightMlaKernels {
    const mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_spotlight_mla.hsaco");
    return .{
        .lse_f16 = try device.getKernel(mod, "hix2_ds41_spotlight_mla_lse_f16"),
        .accum_f16 = try device.getKernel(mod, "hix2_ds41_spotlight_mla_accum_f16"),
    };
}

pub fn validateSpotlightHeadShape(
    sh: *const spotlight_head_mod.SpotlightHead,
    expected_layers: usize,
    expected_heads: usize,
) !void {
    if (expected_layers == 0 or expected_heads == 0 or
        sh.n_global_layers != expected_layers or sh.n_q_heads != expected_heads)
    {
        return error.InvalidSpotlightHeadShape;
    }
}

const WaitingReq = struct {
    req_id: u64,
    prompt_tokens: []u32,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
};

const Slot = struct {
    slot_idx: usize,
    kv: ds41_runner.KvState,
    ngram: engram_mod.NgramHashState = undefined,
    mtp_kv: ?mtp_mod.MtpKvState = null,
    mtp_kv_peers: [abi.HIX2_TP_MAX_WORLD]?mtp_mod.MtpKvState = @splat(null),
    spec_sched: spec.AdaptiveSpecSchedule = .{},
    in_use: bool = false,
    req_id: u64 = 0,
    history: std.ArrayList(u32) = .empty,
    sampling: api.SamplingParams = .{},
    eos_token_id: ?u32 = null,
    orig_prompt_len: usize = 0,
    processed_pos: usize = 0,
    generated_count: usize = 0,
    cached_prompt_tokens: usize = 0,
    pending_first_tok: ?u32 = null,
    prng_state: u64 = 0x517cc1b727220a95,
    draft_prng_state: u64 = 0x9e3779b97f4a7c15,
    last_used: u64 = 0,
    steer_cache_salt: u128 = 0,
    mtp_window_valid_from: usize = 0,
    pending_ckpts: std.ArrayList(WindowCheckpoint) = .empty,
};

/// Only the last hidden row and final rolling window survive DSpark seeding.
/// Drop complete 64-row tiles to preserve the row's position in the GEMM.
pub fn seedPrefixSkip(enabled: bool, world: usize, rows: usize, window: usize) usize {
    if (!enabled or world != 4 or window < 64 or rows <= window) return 0;
    return (rows - window) / 64 * 64;
}

pub const DeepSeek41Engine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: EngineConfig,
    w_ranks: []ds41_weights.DeepSeek41Weights,
    w: *ds41_weights.DeepSeek41Weights,
    rn: ds41_runner.Runner,
    mtp_rt: ?mtp_mod.MtpRuntime = null,
    prompt_tail: ?ds41_cfg.PromptTailPlan = null,
    logits_host: []f32,
    draft_logits_host: []f32 = &.{},
    verify_logits_host: []f32 = &.{},
    verify_scratch: spec.VerifyScratch = .{},
    spec_prior: spec.SpecPriorTracker = .{},
    disk_paths: [abi.HIX2_TP_MAX_WORLD]?[]u8 = @splat(null),

    slots: []Slot,
    waiting: std.ArrayList(WaitingReq) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,
    tick: u64 = 1,
    pf_cursor: usize = 0,
    rr_cursor: usize = 0,
    last_step_was_prefill: bool = false,
    mtp_prof: bool = false,
    eos: backend_mod.EosSet = .{},
    spotlight_k: [abi.HIX2_TP_MAX_WORLD]?SpotlightMlaKernels = @splat(null),
    spotlight_head: ?spotlight_head_mod.SpotlightHead = null,

    total_radix_hits: u64 = 0,
    total_prefill_tokens_saved: u64 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_mtp_drafted: u64 = 0,
    total_mtp_accepted: u64 = 0,
    total_mtp_verify_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    host_prefix_cache: HostPrefixCache = .{},
    prefill_ms_per_tok_ema: f64 = 0.0,
    expert_profile_rec: ?expert_profile_mod.ExpertProfile = null,
    expert_profile_save_path: ?[]const u8 = null,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        model_dir: []const u8,
        mc_in: model_config.ModelConfig,
        cfg: EngineConfig,
        out_log: anytype,
    ) !*DeepSeek41Engine {
        return initEx(allocator, io, device, null, &.{0}, q, sig, hsaco_dir, mem_kind, model_dir, mc_in, cfg, out_log);
    }

    pub fn initEx(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        topo_opt: ?hal.TopologyInfo,
        dev_indices: []const u32,
        q0_opt: ?hal.QueueHandle,
        sig0_opt: ?*hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        model_path: []const u8,
        mc_in: model_config.ModelConfig,
        cfg: EngineConfig,
        out_log: anytype,
    ) !*DeepSeek41Engine {
        if (dev_indices.len == 0 or dev_indices.len > abi.HIX2_TP_MAX_WORLD) return error.UnsupportedTpWorld;
        const eng = try allocator.create(DeepSeek41Engine);
        errdefer allocator.destroy(eng);

        var mc = mc_in;
        if (mc.arch != .deepseek41) return error.UnsupportedModelArchitecture;
        const backend_kind: hal.BackendKind = if (topo_opt) |tp| tp.backend else if (device.gfxTarget(dev_indices[0]) == hal.METAL_GFX_TARGET) .metal else .kfd_aql;
        ds41_runner.validateRunnerConfigEx(&mc, cfg.allow_no_engram, backend_kind) catch |err| {
            if (err == error.UnsupportedEngramLayers) {
                try out_log.print("Error: deepseek41 checkpoint sets engram_layer_mask=0x{x} (Engram layers unsupported yet); pass --allow-no-engram to run body-only\n", .{mc.engram_layer_mask});
            } else if (err == error.UnsupportedQuantMethod) {
                try out_log.print("Error: deepseek41 quant={s} unsupported on {s} backend\n", .{ @tagName(mc.quant_format), @tagName(backend_kind) });
            } else {
                try out_log.print("Error: deepseek41 checkpoint geometry unsupported ({s})\n", .{@errorName(err)});
            }
            return err;
        };

        const tp_world: u32 = @intCast(dev_indices.len);
        const w_ranks = try allocator.alloc(ds41_weights.DeepSeek41Weights, tp_world);
        errdefer allocator.free(w_ranks);
        var loaded_ranks: usize = 0;
        var disk_paths: [abi.HIX2_TP_MAX_WORLD]?[]u8 = @splat(null);
        errdefer {
            for (w_ranks[0..loaded_ranks]) |*wr| wr.deinit();
            for (disk_paths) |dp| if (dp) |p| allocator.free(p);
        }

        const want_offload = (cfg.moe_offload_vram_mb > 0);
        var load_opts = ds41_weights.LoadOptions{
            .allow_no_engram = cfg.allow_no_engram,
            .tokenizer_path = cfg.tokenizer_path,
            .speculator_mode = cfg.speculator_mode,
            .mtp_model_path = cfg.mtp_model_path,
            .moe_offload_pct = cfg.moe_offload_pct,
            .host_embed = cfg.host_embed,
            .fitq2_stage_prefill = cfg.fitq2_stage_prefill,
            .expert_profile = cfg.expert_profile,
            .expert_profile_save = cfg.expert_profile_save,
        };
        var shared_embed_opt: ?ds41_weights.SharedHostEmbed = null;
        errdefer if (shared_embed_opt) |*she| she.deinit(device);
        if (cfg.host_embed and tp_world > 1 and backend_kind != .metal and backend_kind != .cpu) {
            if (try ds41_weights.tryLoadSharedHostEmbed(allocator, io, device, dev_indices, model_path, mc)) |she| {
                shared_embed_opt = she;
                load_opts.shared_embed_va = she.va;
                load_opts.shared_embed_is_bf16 = she.is_bf16;
                const total_gib = @as(f64, @floatFromInt(she.bytes)) / (1024.0 * 1024.0 * 1024.0);
                const saved_gib = total_gib * @as(f64, @floatFromInt(tp_world - 1));
                try out_log.print("[dsv41-weights] shared host_embed=true across {d} ranks ({d:.2} GiB total, saved {d:.2} GiB)\n", .{
                    tp_world,
                    total_gib,
                    saved_gib,
                });
                try out_log.flush();
            }
        }
        var rank_ocfgs: [abi.HIX2_TP_MAX_WORLD]?expert_pager.MoeOffloadConfig = @splat(null);
        for (dev_indices, 0..) |dev_i, ri| {
            if (want_offload) {
                if (cfg.moe_offload_disk_path) |dp| {
                    disk_paths[ri] = try std.fmt.allocPrint(allocator, "{s}.ds41.r{d}.swap", .{ dp, ri });
                }
                rank_ocfgs[ri] = .{
                    .dev_idx = dev_i,
                    .vram_kind = mem_kind,
                    .vram_budget_mb = cfg.moe_offload_vram_mb,
                    .ram_budget_mb = cfg.moe_offload_ram_mb,
                    .disk_path = disk_paths[ri],
                };
            }
        }

        // TP>1 on GPU backends: load every rank concurrently. Each rank touches only its own
        // device (per-device staging/SDMA), shared transfer queues are created up front, and the
        // per-rank safetensors reads overlap, so wall-clock load drops from sum(ranks) to
        // max(rank). Per-rank logs are buffered and replayed in rank order.
        // HIX2_DS41_SERIAL_LOAD=1 restores the sequential loop.
        const parallel_load = tp_world > 1 and backend_kind != .metal and backend_kind != .cpu and
            !(if (util.env.getSlice("HIX2_DS41_SERIAL_LOAD")) |v| std.mem.eql(u8, v, "1") else false);
        if (parallel_load) {
            // Create every device's transfer queues/modules before the rank threads start. KfdAql
            // appends blit queues and modules to shared lists under its mutex, but dispatch reads
            // those lists without it, so creation must not overlap another rank's uploads.
            // The warm-up buffer is plain device VRAM (`.device_cached`, never CPU-mapped, unlike
            // `.host_vram_bar`), so neither copy can bypass the transfer engines: the H2D warms the
            // H2D path (SDMA or blit) and the small D2H always takes the blit path, so the blit
            // queue exists even when H2D uses SDMA or a later allocation falls back to unmapped VRAM.
            {
                var warm_bytes: [4096]u8 = @splat(0);
                for (dev_indices) |dev_i| {
                    const wb = try device.allocMem(dev_i, warm_bytes.len, .device_cached);
                    defer device.freeMem(wb);
                    try device.copyH2D(wb, 0, &warm_bytes);
                    try device.copyD2H(&warm_bytes, wb, 0);
                }
            }
            const RankLoad = struct {
                allocator: std.mem.Allocator,
                io: std.Io,
                device: hal.DeviceHAL,
                dev_i: u32,
                mem_kind: hal.MemKind,
                model_path: []const u8,
                mc: model_config.ModelConfig,
                tp_world: u32,
                rank: u32,
                ocfg: ?expert_pager.MoeOffloadConfig,
                opts: ds41_weights.LoadOptions,
                log: std.Io.Writer.Allocating,
                result: ?ds41_weights.DeepSeek41Weights = null,
                err: ?anyerror = null,

                fn run(self: *@This()) void {
                    self.result = ds41_weights.loadFromPathEx(
                        self.allocator,
                        self.io,
                        self.device,
                        self.dev_i,
                        self.mem_kind,
                        self.model_path,
                        self.mc,
                        self.tp_world,
                        self.rank,
                        self.ocfg,
                        self.opts,
                        &self.log.writer,
                    ) catch |e| blk: {
                        self.err = e;
                        break :blk null;
                    };
                }
            };
            var jobs: [abi.HIX2_TP_MAX_WORLD]RankLoad = undefined;
            var threads: [abi.HIX2_TP_MAX_WORLD]?std.Thread = @splat(null);
            for (dev_indices, 0..) |dev_i, ri| {
                jobs[ri] = .{
                    .allocator = allocator,
                    .io = io,
                    .device = device,
                    .dev_i = dev_i,
                    .mem_kind = mem_kind,
                    .model_path = model_path,
                    .mc = mc,
                    .tp_world = tp_world,
                    .rank = @intCast(ri),
                    .ocfg = rank_ocfgs[ri],
                    .opts = load_opts,
                    .log = std.Io.Writer.Allocating.init(allocator),
                };
            }
            for (0..tp_world) |ri| {
                threads[ri] = std.Thread.spawn(.{ .stack_size = 64 * 1024 * 1024 }, RankLoad.run, .{&jobs[ri]}) catch blk: {
                    jobs[ri].run();
                    break :blk null;
                };
            }
            for (0..tp_world) |ri| if (threads[ri]) |t| t.join();
            var first_err: ?anyerror = null;
            for (0..tp_world) |ri| {
                out_log.writeAll(jobs[ri].log.written()) catch {};
                jobs[ri].log.deinit();
                if (jobs[ri].err) |e| {
                    if (first_err == null) first_err = e;
                }
            }
            if (first_err) |e| {
                for (0..tp_world) |ri| if (jobs[ri].result) |*wr| wr.deinit();
                return e;
            }
            for (0..tp_world) |ri| {
                w_ranks[ri] = jobs[ri].result.?;
                loaded_ranks += 1;
            }
        } else for (dev_indices, 0..) |dev_i, ri| {
            const rank_ocfg = rank_ocfgs[ri];
            w_ranks[ri] = try ds41_weights.loadFromPathEx(
                allocator,
                io,
                device,
                dev_i,
                mem_kind,
                model_path,
                mc,
                tp_world,
                @intCast(ri),
                rank_ocfg,
                load_opts,
                out_log,
            );
            loaded_ranks += 1;
        }

        if (shared_embed_opt) |she| {
            w_ranks[0].embed_host_arena = she.arena;
            shared_embed_opt = null;
        }

        var w_ptrs: [abi.HIX2_TP_MAX_WORLD]*ds41_weights.DeepSeek41Weights = undefined;
        for (0..tp_world) |ri| w_ptrs[ri] = &w_ranks[ri];

        const eff_kv_ring: u32 = if (backend_kind != .metal and backend_kind != .cpu) cfg.kv_resident_tokens else 0;
        const eff_kv_rkv: bool = (eff_kv_ring == 0) and (backend_kind != .metal and backend_kind != .cpu) and ds41_runner.isMlaRkvSupported(cfg.kv_mode, w_ranks[0].mc.head_dim, w_ranks[0].mc.qk_rope_head_dim);
        const eff_kv_i8: bool = (eff_kv_ring == 0) and (!eff_kv_rkv) and (backend_kind != .metal and backend_kind != .cpu) and switch (util.env.getDsv41KvI8Mode()) {
            .on => true,
            .off => false,
            .auto => cfg.kv_i8,
        };
        const eff_kv_mode: kv_pager.KvCacheMode = if (eff_kv_rkv) cfg.kv_mode else if (eff_kv_i8) .int8_per32 else .fp16;
        const rcfg = ds41_runner.RunnerConfig{
            .max_seq_len = cfg.max_seq_len,
            .max_chunk = cfg.max_chunk,
            .prefill_span = cfg.prefill_span,
            .prefill_nax_min_m = cfg.prefill_nax_min_m,
            .nax_row_chunk = cfg.nax_row_chunk,
            .allow_no_engram = cfg.allow_no_engram,
            .kv_resident_tokens = eff_kv_ring,
            .kv_i8 = eff_kv_i8,
            .kv_mode = eff_kv_mode,
            .enforce_zero_eager_decode = cfg.enforce_zero_eager_decode and (backend_kind != .metal and backend_kind != .cpu),
            .min_verify_logits_cap = if (tp_world == 4 and cfg.max_active_seqs >= 2) 24 else 1,
        };
        var rn = try ds41_runner.Runner.initEx(
            allocator,
            io,
            device,
            topo_opt,
            dev_indices,
            q0_opt,
            sig0_opt,
            hsaco_dir,
            mem_kind,
            w_ptrs[0..tp_world],
            rcfg,
        );
        errdefer rn.deinit();
        var expert_profile_rec: ?expert_profile_mod.ExpertProfile = null;
        errdefer if (expert_profile_rec) |*ep| ep.deinit();
        if (cfg.expert_profile_save) |save_path| {
            if (save_path.len > 0) {
                const id = try ds41_weights.checkpointIdentity(allocator, io, model_path, &w_ranks[0].mc, w_ranks[0].quant_mode);
                defer allocator.free(id.checkpoint_fingerprint);
                expert_profile_rec = try expert_profile_mod.ExpertProfile.initForCheckpoint(allocator, id, @intCast(tp_world));
            }
        }

        var mtp_rt_opt: ?mtp_mod.MtpRuntime = null;
        errdefer if (mtp_rt_opt) |*mr| mr.deinit();
        if (w_ranks[0].mtp) |*mw| {
            var peer_inits: [abi.HIX2_TP_MAX_WORLD]mtp_mod.MtpPeerInit = undefined;
            var n_peers: usize = 0;
            if (mw.ep_world > 1) {
                for (1..tp_world) |ri| {
                    const p_mw = if (w_ranks[ri].mtp) |*pm| pm else return error.MissingMtpWeights;
                    const p_rk = &rn.ranks[ri];
                    peer_inits[n_peers] = .{
                        .dev_idx = dev_indices[ri],
                        .q = p_rk.q,
                        .sig = p_rk.sig_ptr,
                        .mw = p_mw,
                        .bk = .{
                            .embed_gather = p_rk.k.embed_gather,
                            .rmsnorm = p_rk.k.rmsnorm,
                            .mhc_gates_p1 = p_rk.k.mhc_gates_p1,
                            .mhc_gates_p2 = p_rk.k.mhc_gates_p2,
                            .mhc_pre_mix = p_rk.k.mhc_pre_mix,
                            .mhc_combine = p_rk.k.mhc_combine,
                            .mhc_collapse = p_rk.k.mhc_collapse,
                            .rope_partial = p_rk.k.rope_partial,
                            .strided_copy_2d = p_rk.k.strided_copy_2d,
                            .copy_rows = p_rk.k.copy_rows,
                            .router_p1 = p_rk.k.router_p1,
                            .router_p2 = p_rk.k.router_p2,
                            .clamped_swiglu = p_rk.k.clamped_swiglu,
                            .moe_accum = p_rk.k.moe_accum,
                            .dense_bf16_gemv = p_rk.k.dense_bf16_gemv,
                            .argmax_f32 = p_rk.k.argmax_f32,
                            .argmax_pair_f32 = p_rk.k.argmax_pair_f32,
                            .ep_filter_routes = p_rk.k.ds41_ep_filter_routes,
                        },
                    };
                    n_peers += 1;
                }
            }
            mtp_rt_opt = try mtp_mod.MtpRuntime.initEx(
                allocator,
                io,
                device,
                dev_indices[0],
                rn.ranks[0].q,
                rn.ranks[0].sig_ptr,
                hsaco_dir,
                mem_kind,
                w_ranks[0].mc,
                mw,
                rn.baseKernels(),
                cfg.max_chunk,
                peer_inits[0..n_peers],
                if (mw.ep_world > 1) (if (rn.tp_group) |*tp| tp else null) else null,
                w_ranks[0].tp_plan.head_sharded,
                w_ranks[0].tp_plan.head_vocab_local,
            );
            mtp_rt_opt.?.setRdnaMode(backend_kind != .metal and backend_kind != .cpu);
            mtp_rt_opt.?.enforce_zero_eager_decode = cfg.enforce_zero_eager_decode and (backend_kind != .metal and backend_kind != .cpu);
        }

        const logits_host = try allocator.alloc(f32, w_ranks[0].mc.vocab_size);
        errdefer allocator.free(logits_host);
        var draft_logits_host: []f32 = &.{};
        errdefer if (draft_logits_host.len > 0) allocator.free(draft_logits_host);
        var verify_logits_host: []f32 = &.{};
        errdefer if (verify_logits_host.len > 0) allocator.free(verify_logits_host);
        if (w_ranks[0].mtp) |*mw| {
            draft_logits_host = try allocator.alloc(f32, @as(usize, mw.block_size) * w_ranks[0].mc.vocab_size);
            verify_logits_host = try allocator.alloc(f32, (@as(usize, mw.block_size) + 1) * w_ranks[0].mc.vocab_size);
        }

        const n_slots = @max(@as(usize, 1), @min(cfg.max_active_seqs, max_batch_slots));
        const slots = try allocator.alloc(Slot, n_slots);
        errdefer allocator.free(slots);
        var slots_inited: usize = 0;
        errdefer {
            for (slots[0..slots_inited]) |*sl| {
                for (&sl.mtp_kv_peers) |*pk| {
                    if (pk.*) |*mk| mk.deinit(device);
                }
                if (sl.mtp_kv) |*mk| mk.deinit(device);
                sl.ngram.deinit();
                sl.history.deinit(allocator);
                sl.kv.deinit(device);
            }
        }
        for (slots, 0..) |*sl, i| {
            var mtp_kv_opt: ?mtp_mod.MtpKvState = if (w_ranks[0].mtp) |*mw|
                try mtp_mod.MtpKvState.init(device, dev_indices[0], mem_kind, &w_ranks[0].mc, mw.stages.len, mw.n_taps)
            else
                null;
            errdefer if (mtp_kv_opt) |*mk| mk.deinit(device);
            var mtp_kv_peers: [abi.HIX2_TP_MAX_WORLD]?mtp_mod.MtpKvState = @splat(null);
            errdefer for (&mtp_kv_peers) |*pk| {
                if (pk.*) |*mk| mk.deinit(device);
            };
            if (w_ranks[0].mtp) |*mw| {
                if (mw.ep_world > 1) {
                    for (1..tp_world) |ri| {
                        mtp_kv_peers[ri - 1] = try mtp_mod.MtpKvState.init(device, dev_indices[ri], mem_kind, &w_ranks[ri].mc, mw.stages.len, mw.n_taps);
                    }
                }
            }
            sl.* = .{
                .slot_idx = i,
                .kv = try ds41_runner.KvState.initEx(device, dev_indices, mem_kind, &w_ranks[0].mc, rcfg),
                .ngram = engram_mod.NgramHashState.init(allocator),
                .mtp_kv = mtp_kv_opt,
                .mtp_kv_peers = mtp_kv_peers,
            };
            slots_inited += 1;
        }

        const mtp_prof = if (std.c.getenv(util.env.Names.mtp_prof)) |raw|
            !std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")
        else
            false;
        const prompt_tail: ?ds41_cfg.PromptTailPlan = if (cfg.approx_prefill)
            ds41_cfg.PromptTailPlan.forModel(&w_ranks[0].mc, if (mtp_rt_opt) |*mr| mr.mw.block_size else 0)
        else
            null;
        eng.* = .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .w_ranks = w_ranks,
            .w = &w_ranks[0],
            .rn = rn,
            .mtp_rt = mtp_rt_opt,
            .prompt_tail = prompt_tail,
            .logits_host = logits_host,
            .draft_logits_host = draft_logits_host,
            .verify_logits_host = verify_logits_host,
            .mtp_prof = mtp_prof,
            .verify_scratch = .{},
            .spec_prior = .{},
            .disk_paths = disk_paths,
            .slots = slots,
            .host_prefix_cache = .{
                .max_bytes = if (eff_kv_ring > 0 or prompt_tail != null) 0 else if (cfg.host_prefix_cache_max_bytes > 0) cfg.host_prefix_cache_max_bytes else autoHostPrefixCacheBudgetBytes(readEffectiveLinuxMemAvailableBytes()),
            },
        };
        if (backend_kind != .metal and backend_kind != .cpu) {
            eng.loadSpotlightKernels(io, hsaco_dir) catch {
                eng.spotlight_k = @splat(null);
            };
        }
        if (cfg.spotlight_head_path) |sh_path| {
            eng.spotlight_head = try spotlight_head_mod.SpotlightHead.loadFromFileForShape(
                allocator,
                io,
                sh_path,
                eng.numMlaLayers(),
                eng.numQHeads(),
            );
        }
        errdefer if (eng.spotlight_head) |*sh| sh.deinit();
        for (0..tp_world) |ri| {
            eng.rn.ranks[ri].w = &eng.w_ranks[ri];
        }
        rebindMtpTpGroup(&eng.mtp_rt, &eng.rn);
        if (expert_profile_rec != null) {
            eng.expert_profile_rec = expert_profile_rec;
            eng.expert_profile_save_path = cfg.expert_profile_save;
            expert_profile_rec = null;
            try eng.rn.attachExpertProfile(&eng.expert_profile_rec.?, eng.expert_profile_save_path.?, eng.w_ranks[0].fitq2_expert_perms);
        }
        if (cfg.capture_resid_dir) |cdir| {
            try eng.rn.enableResidCapture(io, cdir);
        }
        if (cfg.steer_file) |sf| {
            try eng.rn.attachSteer(io, hsaco_dir, mem_kind, sf, cfg.steer_alpha, cfg.steer_layers, cfg.steer_allow_hook_mismatch);
            if (eng.rn.steer) |*st| {
                var active_cnt: u32 = 0;
                for (st.plan.layer_active) |a| {
                    if (a) active_cnt += 1;
                }
                std.debug.print(
                    "[hix2-steer] deepseek41 loaded GLP v{d} mode={s} hook={s} rank={d} orthonormal={} active_layers={d}/{d} default_alpha={d:.4} (weightle.ss by @msuiche)\n",
                    .{
                        st.plan.spec_version,
                        @tagName(st.plan.mode),
                        @tagName(st.plan.hook_point),
                        st.plan.rank,
                        st.plan.orthonormal,
                        active_cnt,
                        st.plan.num_layers,
                        st.default_alpha,
                    },
                );
            }
        }
        if (mc.eosTokenSlice().len > 0) eng.eos.set(mc.eosTokenSlice());
        return eng;
    }

    fn rebindMtpTpGroup(mtp_rt_opt: *?mtp_mod.MtpRuntime, rn: *ds41_runner.Runner) void {
        if (mtp_rt_opt.*) |*mr| {
            if (mr.mw.ep_world > 1) {
                mr.tp_group = if (rn.tp_group) |*tp| tp else null;
            }
        }
    }

    pub fn deinit(self: *DeepSeek41Engine) void {
        if (self.spotlight_head) |*sh| sh.deinit();
        for (self.waiting.items) |wr| self.allocator.free(wr.prompt_tokens);
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        for (self.slots) |*sl| {
            for (sl.pending_ckpts.items) |*ck| ck.deinit(self.allocator);
            sl.pending_ckpts.deinit(self.allocator);
            for (&sl.mtp_kv_peers) |*pk| {
                if (pk.*) |*mk| mk.deinit(self.device);
            }
            if (sl.mtp_kv) |*mk| mk.deinit(self.device);
            sl.ngram.deinit();
            sl.history.deinit(self.allocator);
            sl.kv.deinit(self.device);
        }
        self.allocator.free(self.slots);
        self.host_prefix_cache.deinit(self.allocator);
        self.verify_scratch.deinit(self.allocator);
        if (self.draft_logits_host.len > 0) self.allocator.free(self.draft_logits_host);
        if (self.verify_logits_host.len > 0) self.allocator.free(self.verify_logits_host);
        self.allocator.free(self.logits_host);
        if (self.mtp_rt) |*mr| mr.deinit();
        self.rn.flushExpertProfile();
        self.rn.deinit();
        if (self.expert_profile_rec) |*ep| ep.deinit();
        for (self.w_ranks) |*wr| wr.deinit();
        self.allocator.free(self.w_ranks);
        for (self.disk_paths) |dp| if (dp) |p| self.allocator.free(p);
        self.allocator.destroy(self);
    }

    pub fn setEosTokens(self: *DeepSeek41Engine, ids: []const u32) void {
        self.eos.set(ids);
    }

    pub fn backend(self: *DeepSeek41Engine) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(DeepSeek41Engine, self);
    }

    pub fn enqueue(
        self: *DeepSeek41Engine,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        if (images.len > 0) return error.UnsupportedMultimodal;
        if (prompt_tokens.len == 0 or prompt_tokens.len >= self.cfg.max_seq_len) return error.PromptTooLong;
        const rid = self.next_req_id;
        self.next_req_id += 1;
        const copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(copy);
        try self.waiting.append(self.allocator, .{
            .req_id = rid,
            .prompt_tokens = copy,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
        });
        return rid;
    }

    pub fn cancelRequest(self: *DeepSeek41Engine, req_id: u64) bool {
        for (self.waiting.items, 0..) |wr, i| {
            if (wr.req_id == req_id) {
                self.allocator.free(wr.prompt_tokens);
                _ = self.waiting.orderedRemove(i);
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use and sl.req_id == req_id) {
                sl.in_use = false;
                sl.pending_first_tok = null;
                sl.processed_pos = 0; // Invalidate prefix cache when cancelled mid-flight
                sl.mtp_window_valid_from = 0;
                self.clearSlotPendingCkpts(sl);
                sl.ngram.reset();
                if (sl.mtp_kv) |*mk| mk.reset();
                for (&sl.mtp_kv_peers) |*pk| {
                    if (pk.*) |*mk| mk.reset();
                }
                sl.history.clearRetainingCapacity();
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        return false;
    }

    fn commonPrefix(a: []const u32, b: []const u32) usize {
        const n = @min(a.len, b.len);
        var i: usize = 0;
        while (i < n and a[i] == b[i]) i += 1;
        return i;
    }

    pub fn effectiveSteerCacheSalt(self: *const DeepSeek41Engine, req_alpha: ?f32) u128 {
        const glp_salt: u128 = if (self.rn.steer) |*st| st.cacheSalt(req_alpha, null) else 0;
        const ap_salt: u128 = if (self.rn.act_prog) |*ap| ap.cacheSalt(req_alpha) else 0;
        if (glp_salt == 0) return ap_salt;
        if (ap_salt == 0) return glp_salt;
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var buf: [32]u8 = undefined;
        std.mem.writeInt(u128, buf[0..16], glp_salt, .little);
        std.mem.writeInt(u128, buf[16..32], ap_salt, .little);
        hasher.update(&buf);
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const s = std.mem.readInt(u128, digest[0..16], .little);
        return if (s == 0) 1 else s;
    }

    fn clearSlotPendingCkpts(self: *DeepSeek41Engine, sl: *Slot) void {
        for (sl.pending_ckpts.items) |*ck| {
            self.host_prefix_cache.pending_ckpt_bytes -|= ck.total_bytes;
            ck.deinit(self.allocator);
        }
        sl.pending_ckpts.clearRetainingCapacity();
    }

    fn resetSlotMtpKv(sl: *Slot) void {
        if (sl.mtp_kv) |*mk| mk.reset();
        for (&sl.mtp_kv_peers) |*pk| {
            if (pk.*) |*mk| mk.reset();
        }
    }

    fn maybeSnapshotSlot(self: *DeepSeek41Engine, sl: *Slot, pinned_idx: ?*usize) struct { ms: f64, bytes: usize, failed: bool = false } {
        if (self.host_prefix_cache.max_bytes == 0 or sl.kv.kv_ring_active) return .{ .ms = 0.0, .bytes = 0 };
        const pos = sl.processed_pos;
        if (pos < self.host_prefix_cache.min_tokens or pos > sl.history.items.len) return .{ .ms = 0.0, .bytes = 0 };
        const toks = sl.history.items[0..pos];
        if (self.host_prefix_cache.hasExact(toks, sl.steer_cache_salt)) {
            self.clearSlotPendingCkpts(sl);
            return .{ .ms = 0.0, .bytes = 0 };
        }
        var moved_pending_bytes: usize = 0;
        for (sl.pending_ckpts.items) |*ck| moved_pending_bytes +|= ck.total_bytes;
        // Preflight exact snapshot bytes and make room via LRU eviction BEFORE allocating
        // or issuing any D2H KV copies so oversized snapshots never spike host memory.
        const est_snap_bytes = HostPrefixSnapshot.estimateBytes(&sl.kv, pos, sl.ngram.history.items.len);
        const need_total = est_snap_bytes +| moved_pending_bytes;
        if (est_snap_bytes == 0 or need_total > self.host_prefix_cache.max_bytes) {
            self.clearSlotPendingCkpts(sl);
            return .{ .ms = 0.0, .bytes = 0 };
        }
        while (self.host_prefix_cache.used_bytes +| self.host_prefix_cache.pending_ckpt_bytes +| est_snap_bytes > self.host_prefix_cache.max_bytes) {
            if (!self.host_prefix_cache.evictOneLru(self.allocator, pinned_idx)) {
                self.clearSlotPendingCkpts(sl);
                return .{ .ms = 0.0, .bytes = 0 };
            }
        }
        const do_prof_h = self.rn.prof_phases or self.rn.prof_prefill;
        const t0 = if (do_prof_h) std.Io.Timestamp.now(self.rn.io, .awake) else undefined;
        const snap = HostPrefixSnapshot.captureFromSlot(
            self.allocator,
            self.device,
            &sl.kv,
            toks,
            sl.ngram.history.items,
            sl.steer_cache_salt,
            sl.sampling.prompt_cache_key_hash,
            sl.last_used,
            &sl.pending_ckpts,
        ) catch {
            const err_ms = if (do_prof_h) @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(self.rn.io, .awake)).nanoseconds)) / 1.0e6 else 0.0;
            return .{ .ms = err_ms, .bytes = 0, .failed = true };
        };
        const snap_bytes = snap.total_bytes -| moved_pending_bytes;
        // Ownership of `sl.pending_ckpts` transferred into `snap`; debit pending before `insert()` charges `used_bytes`.
        self.host_prefix_cache.pending_ckpt_bytes -|= moved_pending_bytes;
        self.host_prefix_cache.insert(self.allocator, snap, pinned_idx) catch {};
        const ms = if (do_prof_h) @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(self.rn.io, .awake)).nanoseconds)) / 1.0e6 else 0.0;
        return .{ .ms = ms, .bytes = snap_bytes };
    }

    pub fn computeAdaptivePrefillChunk(
        rem: usize,
        max_chunk: u32,
        has_ready_decode: bool,
        ms_per_tok_ema: f64,
        target_ms: f64,
    ) usize {
        return computeAdaptivePrefillChunkEx(rem, max_chunk, has_ready_decode, ms_per_tok_ema, target_ms, MIXED_PREFILL_MIN_CHUNK);
    }

    pub fn computeAdaptivePrefillChunkEx(
        rem: usize,
        max_chunk: u32,
        has_ready_decode: bool,
        ms_per_tok_ema: f64,
        target_ms: f64,
        min_chunk: u32,
    ) usize {
        if (rem == 0) return 0;
        const max_c: usize = @max(@as(usize, 1), max_chunk);
        if (!has_ready_decode) return @min(rem, max_c);
        const ceil_c: usize = @min(max_c, @as(usize, MIXED_PREFILL_MAX_CHUNK));
        const floor_c: usize = @min(ceil_c, @as(usize, min_chunk));
        if (ms_per_tok_ema <= 0.0) return @min(rem, @min(ceil_c, @as(usize, 256)));
        const raw_f = target_ms / ms_per_tok_ema;
        if (raw_f <= @as(f64, @floatFromInt(floor_c))) return @min(rem, floor_c);
        const raw: usize = @intFromFloat(@min(raw_f, @as(f64, @floatFromInt(ceil_c))));
        const aligned = (raw / MIXED_PREFILL_CHUNK_ALIGN) * MIXED_PREFILL_CHUNK_ALIGN;
        return @min(rem, std.math.clamp(aligned, floor_c, ceil_c));
    }

    pub fn updatePrefillMsPerTokEma(prev_ema: f64, elapsed_ns: i96, chunk_tokens: usize) f64 {
        if (chunk_tokens < 32 or elapsed_ns <= 0) return prev_ema;
        const sample = (@as(f64, @floatFromInt(elapsed_ns)) / 1.0e6) / @as(f64, @floatFromInt(chunk_tokens));
        if (prev_ema <= 0.0) return sample;
        return 0.7 * prev_ema + 0.3 * sample;
    }

    pub fn alignChunkToCheckpoint(start_pos: usize, chunk: usize, ckpt_interval: usize) usize {
        if (chunk == 0 or ckpt_interval == 0) return chunk;
        const next_boundary = ((start_pos / ckpt_interval) + 1) * ckpt_interval;
        if (start_pos < next_boundary and start_pos + chunk > next_boundary) {
            return next_boundary - start_pos;
        }
        return chunk;
    }

    fn hasReadyDecode(self: *const DeepSeek41Engine) bool {
        for (self.slots) |*sl| {
            if (slotReadyToDecode(sl)) return true;
        }
        return false;
    }

    fn admitWaiting(self: *DeepSeek41Engine) !void {
        while (self.waiting.items.len > 0) {
            const wr0 = self.waiting.items[0];
            const wr_salt = self.effectiveSteerCacheSalt(wr0.sampling.steer_alpha);
            // Candidate A: zero-copy exact-continuation hit on an idle VRAM slot.
            var hit_slot: ?*Slot = null;
            var hit_len: usize = 0;
            if (self.rn.resid_capture == null) {
                for (self.slots) |*sl| {
                    if (sl.in_use or sl.processed_pos == 0) continue;
                    if (sl.steer_cache_salt != wr_salt) continue;
                    if (sl.processed_pos < wr0.prompt_tokens.len and sl.processed_pos <= sl.history.items.len) {
                        const cp = commonPrefix(sl.history.items[0..sl.processed_pos], wr0.prompt_tokens);
                        if (cp == sl.processed_pos and cp > hit_len) {
                            hit_slot = sl;
                            hit_len = cp;
                        }
                    }
                }
            }

            // Candidate B: host-RAM LRU snapshot (exact or divergent-suffix checkpoint)
            // enabling concurrent multi-slot sharing and multi-session warm reuse.
            const snap_match = if (self.host_prefix_cache.max_bytes > 0)
                self.host_prefix_cache.findBestMatch(wr0.prompt_tokens, wr_salt, wr0.sampling.prompt_cache_key_hash)
            else
                null;
            const use_snap = (snap_match != null and snap_match.?.hit_len > hit_len);

            var tgt: ?*Slot = if (use_snap) null else hit_slot;
            if (tgt == null) {
                var best_lru: u64 = std.math.maxInt(u64);
                for (self.slots) |*sl| {
                    if (sl.in_use) continue;
                    const key: u64 = if (sl.processed_pos == 0) 0 else sl.last_used;
                    if (key < best_lru) {
                        best_lru = key;
                        tgt = sl;
                    }
                }
            }
            const sl = tgt orelse break;
            const wr = self.waiting.orderedRemove(0);
            defer self.allocator.free(wr.prompt_tokens);

            // Preserve any un-snapshotted evicted prefix (e.g. prompt + generated reply for multi-turn chat)
            // without evicting or invalidating the host snapshot index we are about to restore.
            var pinned_entry_idx: usize = if (use_snap) snap_match.?.entry_idx else 0;
            if (use_snap or hit_slot != sl) {
                const pinned_ptr: ?*usize = if (use_snap) &pinned_entry_idx else null;
                _ = self.maybeSnapshotSlot(sl, pinned_ptr);
            }
            self.clearSlotPendingCkpts(sl);

            sl.in_use = true;
            sl.req_id = wr.req_id;
            sl.sampling = wr.sampling;
            sl.eos_token_id = wr.eos_token_id;
            sl.orig_prompt_len = wr.prompt_tokens.len;
            sl.generated_count = 0;
            sl.pending_first_tok = null;
            sl.prng_state = if (wr.sampling.seed != 0) blk: {
                const mixed = util.common.splitmix64Mix(wr.sampling.seed);
                break :blk if (mixed == wr.sampling.seed) (mixed ^ 0x9E3779B97F4A7C15) else mixed;
            } else (0x517cc1b727220a95 ^ wr.req_id);
            sl.draft_prng_state = sl.prng_state ^ 0x9E3779B97F4A7C15;
            const max_draft: u32 = if (self.mtp_rt) |*mr| mr.mw.block_size else 1;
            sl.spec_sched = if (self.rn.is_metal and self.w.quant_mode == .trellismx and max_draft >= 4) .{
                .max_draft = max_draft,
                // Metal TrellisMX m=6 verify/m=1 ratio is ~2.7x; bypass below break-even acceptance (~0.56) so low-alpha long prompts stay at m=1 speed.
                .min_ema = 0.56,
                .k4_ema = 0.56,
                .k2_ema = 0.56,
                .cooldown_interval = 32,
                .probe_backoff_max = 2,
            } else .{
                .max_draft = max_draft,
            };
            sl.spec_sched.seedFromPrior(&self.spec_prior);
            self.tick += 1;
            sl.last_used = self.tick;

            sl.steer_cache_salt = wr_salt;
            resetSlotMtpKv(sl);
            if (!use_snap and hit_slot == sl and hit_len > 0) {
                sl.cached_prompt_tokens = hit_len;
                sl.mtp_window_valid_from = hit_len;
                sl.ngram.truncate(hit_len);
                self.total_radix_hits += 1;
                self.total_prefill_tokens_saved += hit_len;
            } else if (use_snap) {
                const sm = snap_match.?;
                const snap_entry = &self.host_prefix_cache.entries.items[pinned_entry_idx];
                snap_entry.last_used = self.tick;
                if (snap_entry.restoreIntoSlot(self.allocator, self.device, &sl.kv, &sl.ngram, sm.ckpt_idx)) |restored_pos| {
                    sl.processed_pos = restored_pos;
                    sl.cached_prompt_tokens = restored_pos;
                    sl.mtp_window_valid_from = restored_pos;
                    self.total_radix_hits += 1;
                    self.total_prefill_tokens_saved += restored_pos;
                } else |_| {
                    sl.processed_pos = 0;
                    sl.cached_prompt_tokens = 0;
                    sl.mtp_window_valid_from = 0;
                    sl.ngram.reset();
                }
            } else {
                sl.processed_pos = 0;
                sl.cached_prompt_tokens = 0;
                sl.mtp_window_valid_from = 0;
                sl.ngram.reset();
            }
            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, wr.prompt_tokens);
        }
    }

    fn pickNextTokenAtRow(self: *DeepSeek41Engine, sl: *Slot, greedy_tok: u32, row_idx: usize) !u32 {
        if (util.sampling.isGreedy(sl.sampling)) return greedy_tok;
        try self.rn.readLogitRow(row_idx, self.logits_host);
        const u: f32 = @floatCast(util.sampling.nextPrngU01(&sl.prng_state, sl.sampling.seed));
        return util.sampling.sampleFromLogits(self.logits_host, sl.sampling, 0.0, u);
    }

    fn pickNextToken(self: *DeepSeek41Engine, sl: *Slot, greedy_tok: u32) !u32 {
        return self.pickNextTokenAtRow(sl, greedy_tok, 0);
    }

    fn willStopAtEmit(self: *const DeepSeek41Engine, sl: *const Slot, tok: u32, next_generated: usize, pos_after: usize) bool {
        if (self.eos.contains(sl.eos_token_id, tok)) return true;
        return (sl.sampling.max_tokens > 0 and next_generated >= sl.sampling.max_tokens) or
            (pos_after + 1 >= self.cfg.max_seq_len);
    }

    /// Returns the number of accepted draft tokens that remain pre-stop (`0..n_acc`),
    /// along with whether an accepted draft itself triggered stop before `tail_tok`.
    fn stopTrimAcceptedCount(
        self: *const DeepSeek41Engine,
        sl: *const Slot,
        p_pos: usize,
        accepted_drafts: []const u32,
    ) mtp_core.StopTrimResult {
        const Ctx = struct { eng: *const DeepSeek41Engine, slot: *const Slot, base_pos: usize };
        return mtp_core.trimAcceptedAtStop(Ctx{ .eng = self, .slot = sl, .base_pos = p_pos }, accepted_drafts, struct {
            fn check(ctx: Ctx, dtok: u32, ai: usize) bool {
                return ctx.eng.willStopAtEmit(ctx.slot, dtok, ctx.slot.generated_count + ai + 1, ctx.base_pos + ai + 1);
            }
        }.check);
    }

    fn finishSlot(self: *DeepSeek41Engine, sl: *Slot, tok: ?u32, reason: []const u8) !void {
        sl.in_use = false;
        self.tick += 1;
        sl.last_used = self.tick;
        sl.spec_sched.observeRetire(&self.spec_prior);
        self.total_requests_completed += 1;
        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok orelse 0,
            .emit_text = (tok != null),
            .finished = true,
            .finish_reason = reason,
            .prompt_tokens = sl.orig_prompt_len,
            .completion_tokens = sl.generated_count,
            .cached_prompt_tokens = sl.cached_prompt_tokens,
        });
    }

    fn emitSlotToken(self: *DeepSeek41Engine, sl: *Slot, tok: u32, pos_after: usize) !bool {
        sl.generated_count += 1;
        const is_eos = self.eos.contains(sl.eos_token_id, tok);
        const max_hit = (sl.sampling.max_tokens > 0 and sl.generated_count >= sl.sampling.max_tokens) or
            (pos_after + 1 >= self.cfg.max_seq_len);
        if (is_eos or max_hit) {
            sl.processed_pos = pos_after;
            sl.ngram.truncate(pos_after);
            try self.finishSlot(sl, tok, if (is_eos) "stop" else "length");
            return true;
        }
        try sl.history.append(self.allocator, tok);
        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .emit_text = true,
            .finished = false,
            .finish_reason = "",
            .prompt_tokens = sl.orig_prompt_len,
            .completion_tokens = sl.generated_count,
            .cached_prompt_tokens = sl.cached_prompt_tokens,
        });
        return false;
    }

    pub fn effectiveVerifyTopP(top_p: f32) f64 {
        return if (top_p <= 0.0 or top_p >= 1.0) 1.0 else @floatCast(top_p);
    }

    fn activeDecodeCount(self: *const DeepSeek41Engine) u32 {
        var c: u32 = 0;
        for (self.slots) |sl| {
            if (sl.in_use and sl.processed_pos >= sl.orig_prompt_len) c += 1;
        }
        return @max(c, 1);
    }

    fn slotReadyToDecode(sl: *const Slot) bool {
        return sl.in_use and sl.processed_pos >= sl.orig_prompt_len and sl.processed_pos < sl.history.items.len;
    }

    fn slotMtpWindowReady(sl: *const Slot, mk: *const mtp_mod.MtpKvState) bool {
        if (!mk.has_seeded) return false;
        if (sl.mtp_window_valid_from == 0) return true;
        return sl.processed_pos >= sl.mtp_window_valid_from +| mk.window_cap;
    }

    fn slotWillMtpVerify(self: *const DeepSeek41Engine, sl: *const Slot, active_dec: u32) bool {
        const mr = if (self.mtp_rt) |*m| m else return false;
        const mk = if (sl.mtp_kv) |*m| m else return false;
        if (!slotMtpWindowReady(sl, mk)) return false;
        const p_pos = sl.processed_pos;
        const rem_gen: usize = if (sl.sampling.max_tokens > 0)
            (sl.sampling.max_tokens -| sl.generated_count)
        else
            std.math.maxInt(usize);
        const rem_ctx: usize = self.cfg.max_seq_len -| (p_pos + 1);
        const max_k_avail: usize = @min(rem_gen -| 1, rem_ctx -| 1);
        if (max_k_avail == 0) return false;
        if (self.cfg.mtp_steps != .auto) {
            return @min(mr.mw.block_size, @as(u32, @backingInt(self.cfg.mtp_steps))) >= 1;
        }
        if (sl.spec_sched.selectK(active_dec) > 0) return true;
        if (active_dec <= 2 and sl.spec_sched.max_draft > 0) {
            const interval = sl.spec_sched.effectiveProbeInterval();
            if (interval > 0 and (sl.spec_sched.cooldown_steps +% 1) >= interval) return true;
        }
        return false;
    }

    pub fn jointDraftCap(limit: usize, steps: u32, acceptance: f64) usize {
        const depth: usize = if (steps < 4) 3 else if (acceptance < 0.38) 1 else if (acceptance < 0.52) 2 else if (acceptance >= 0.84) 5 else 3;
        return @min(limit, depth);
    }

    /// Jointly draft and target-verify 2..4 greedy DSpark sequences in one TP=4 sweep.
    /// Returns false when ineligible so `stepDecodeTurn` falls back to its existing paths.
    fn stepJointVerify(self: *DeepSeek41Engine, active_dec: u32) !bool {
        if (active_dec < 2) return false;
        const mr = if (self.mtp_rt) |*m| m else return false;
        if (self.rn.is_metal or self.rn.ranks.len != 4 or mr.peers.len != 3) return false;
        if (self.rn.rcfg.enforce_zero_eager_decode) return false;
        const row_budget: usize = @min(@as(usize, 21), @min(self.rn.verify_logits_cap, self.rn.rcfg.max_chunk));
        if (row_budget < 4) return false;

        const JointSeg = struct {
            idx: usize,
            cap: usize,
            off: usize = 0,
            width: u32 = 0,
        };
        const max_joint_slots: usize = @min(@as(usize, 4), row_budget / 2);
        var segs: [4]JointSeg = undefined;
        var n: usize = 0;
        const n_slots = self.slots.len;
        for (0..n_slots) |off| {
            if (n >= max_joint_slots) break;
            const idx = (self.rr_cursor + off) % n_slots;
            const sl = &self.slots[idx];
            if (!slotReadyToDecode(sl)) continue;
            if (!util.sampling.isGreedy(sl.sampling) or sl.sampling.steer_alpha != null) continue;
            if (!self.slotWillMtpVerify(sl, active_dec)) continue;
            const mk = if (sl.mtp_kv) |*m| m else continue;
            if (!slotMtpWindowReady(sl, mk)) continue;
            var peers_ok = true;
            for (0..3) |pi| {
                if (sl.mtp_kv_peers[pi] == null) {
                    peers_ok = false;
                    break;
                }
            }
            if (!peers_ok) continue;
            const p_pos = sl.processed_pos;
            const rem_gen: usize = if (sl.sampling.max_tokens > 0)
                (sl.sampling.max_tokens -| sl.generated_count)
            else
                std.math.maxInt(usize);
            const rem_ctx: usize = self.cfg.max_seq_len -| (p_pos + 1);
            const max_kv_draft: usize = @min(@as(usize, sl.kv.max_verify_tokens), @as(usize, sl.kv.window_cap)) -| 1;
            const max_k_avail: usize = @min(@min(rem_gen -| 1, rem_ctx -| 1), max_kv_draft);
            const want_limit: usize = if (self.cfg.mtp_steps != .auto)
                @min(mr.mw.block_size, @as(u32, @backingInt(self.cfg.mtp_steps)))
            else
                mr.mw.block_size;
            const cap_k = @min(max_k_avail, jointDraftCap(want_limit, sl.spec_sched.verify_steps, sl.spec_sched.ema_accept));
            if (cap_k == 0) continue;
            segs[n] = .{ .idx = idx, .cap = cap_k };
            n += 1;
        }
        if (n < 2) return false;

        var peer_emb_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var peer_head_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..3) |pi| {
            peer_emb_vas[pi] = self.w_ranks[pi + 1].embed_va;
            peer_head_vas[pi] = self.w_ranks[pi + 1].head_va;
        }

        const use_batch_draft = blk_bd: {
            if (!(mr.batch_enabled and self.w.quant_mode == .fitq2 and
                mr.mw.block_size == 5 and mr.head_sharded and mr.tp_group != null and
                mr.mk.markov_bias_step != null and mr.bk.argmax_pair_f32 != null and
                (mr.greedy_score_limit == 0 or mr.greedy_score_limit >= 5)))
                break :blk_bd false;
            for (mr.peers) |p| {
                if (p.mk.markov_bias_step == null or p.bk.argmax_pair_f32 == null) break :blk_bd false;
            }
            break :blk_bd true;
        };
        var drafts: [4]mtp_mod.MtpDraftOutput = undefined;
        if (use_batch_draft) {
            var inp: mtp_mod.DraftBatch = .{
                .n = n,
                .embeds = undefined,
                .heads = undefined,
                .embed_bf16 = self.w.embed_is_bf16,
                .head_bf16 = self.w.head_is_bf16,
            };
            for (0..4) |ri| {
                inp.embeds[ri] = self.w_ranks[ri].embed_va;
                inp.heads[ri] = self.w_ranks[ri].head_va;
            }
            for (segs[0..n], 0..) |seg, i| {
                const sl = &self.slots[seg.idx];
                inp.anchors[i] = sl.history.items[sl.processed_pos];
                inp.kv[0][i] = &sl.mtp_kv.?;
                for (0..3) |pi| inp.kv[pi + 1][i] = &sl.mtp_kv_peers[pi].?;
            }
            drafts = try mr.draftBatch(&inp);
        } else {
            for (segs[0..n], 0..) |seg, i| {
                const sl = &self.slots[seg.idx];
                const mk = &sl.mtp_kv.?;
                var peer_kv_ptrs: [abi.HIX2_TP_MAX_WORLD]?*mtp_mod.MtpKvState = @splat(null);
                for (0..3) |pi| peer_kv_ptrs[pi] = &sl.mtp_kv_peers[pi].?;
                drafts[i] = try mr.draftBlockEx(
                    mk,
                    peer_kv_ptrs[0..3],
                    sl.history.items[sl.processed_pos],
                    self.w.embed_va,
                    peer_emb_vas[0..3],
                    self.w.embed_is_bf16,
                    self.w.head_va,
                    peer_head_vas[0..3],
                    self.w.head_is_bf16,
                    sl.sampling,
                    &sl.draft_prng_state,
                    null,
                );
            }
        }

        var refs: [24]ds41_runner.BatchSlotRef = undefined;
        var tokens: [24]u32 = undefined;
        var greedy: [24]u32 = undefined;
        var used: usize = 0;
        var seg_count: usize = 0;
        for (segs[0..n], 0..) |*seg, i| {
            const rem_slots = n - i;
            const rem_rows = row_budget -| used;
            const reserve_tail = (rem_slots - 1) * 2;
            if (rem_rows < reserve_tail + 2) break;
            var eff_k: usize = @min(seg.cap, rem_rows - reserve_tail - 1);
            for (1..eff_k) |di| {
                if (drafts[i].confidences[di] < -1.5) {
                    eff_k = di;
                    break;
                }
            }
            const sl = &self.slots[seg.idx];
            const pos = sl.processed_pos;
            const width: u32 = @intCast(eff_k + 1);
            seg.off = used;
            seg.width = width;
            tokens[used] = sl.history.items[pos];
            @memcpy(tokens[used + 1 .. used + width], drafts[i].tokens[0..eff_k]);
            for (0..width) |j| {
                refs[used + j] = .{
                    .verify_rows = if (j == 0) width else 0,
                    .kv = &sl.kv,
                    .start_pos = @intCast(pos + j),
                    .ngram = &sl.ngram,
                };
            }
            used += width;
            seg_count += 1;
        }
        if (seg_count < 2) return false;

        try self.rn.forwardBatchStep(refs[0..used], tokens[0..used], greedy[0..used], true);

        for (segs[0..seg_count]) |seg| {
            const sl = &self.slots[seg.idx];
            const pos = sl.processed_pos;
            const k: usize = seg.width - 1;
            const proposed = tokens[seg.off + 1 ..][0..k];
            const target = greedy[seg.off..][0..seg.width];
            const vr = spec.driver.verifyGreedyPreds(proposed, target);
            const n_acc = vr.n_accepted;
            const tail_tok = vr.bonus_or_fix_tok;
            const trim = self.stopTrimAcceptedCount(sl, pos, proposed[0..n_acc]);
            const keep_acc = trim.keep_acc;
            sl.spec_sched.observeRenewal(@intCast(n_acc), @intCast(k));
            self.total_mtp_drafted += k;
            self.total_mtp_accepted += n_acc;
            self.total_mtp_verify_steps += 1;
            self.total_decode_steps += keep_acc + 1;

            if (keep_acc < k) {
                try self.rn.restoreVerifyBackup(&sl.kv, @intCast(pos), @intCast(keep_acc), @intCast(k));
                sl.ngram.truncate(pos + keep_acc + 1);
            }
            const mk = &sl.mtp_kv.?;
            var peer_kv: [abi.HIX2_TP_MAX_WORLD]?*mtp_mod.MtpKvState = @splat(null);
            var taps_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            const tap_row_bytes: u64 = @as(u64, mk.taps_elems) * 4;
            taps_vas[0] = self.rn.rank_dspark_taps_va[0] + @as(u64, seg.off) * tap_row_bytes;
            for (0..3) |pi| {
                peer_kv[pi] = &sl.mtp_kv_peers[pi].?;
                taps_vas[pi + 1] = self.rn.rank_dspark_taps_va[pi + 1] + @as(u64, seg.off) * tap_row_bytes;
            }
            try mr.seedFromTapsEx(mk, peer_kv[0..3], taps_vas[0..4], @intCast(keep_acc + 1), @intCast(pos));

            sl.processed_pos = pos + keep_acc + 1;
            var stopped = false;
            for (0..n_acc) |ai| {
                if (try self.emitSlotToken(sl, proposed[ai], pos + ai + 1)) {
                    stopped = true;
                    break;
                }
            }
            if (!stopped and !trim.stopped_in_drafts) {
                _ = try self.emitSlotToken(sl, tail_tok, pos + n_acc + 1);
            }
        }
        self.rr_cursor = (segs[seg_count - 1].idx + 1) % n_slots;
        return true;
    }

    fn stepDecodeTurn(self: *DeepSeek41Engine) !bool {
        const n = self.slots.len;
        const active_dec = self.activeDecodeCount();
        if (try self.stepJointVerify(active_dec)) return true;
        for (0..n) |off| {
            const idx = (self.rr_cursor + off) % n;
            const sl = &self.slots[idx];
            if (!slotReadyToDecode(sl)) continue;

            const p_pos = sl.processed_pos;
            const anchor_tok = sl.history.items[p_pos];

            if (self.mtp_rt) |*mr| {
                if (sl.mtp_kv) |*mk| {
                    if (slotMtpWindowReady(sl, mk)) {
                        const rem_gen: usize = if (sl.sampling.max_tokens > 0)
                            (sl.sampling.max_tokens -| sl.generated_count)
                        else
                            std.math.maxInt(usize);
                        const rem_ctx: usize = self.cfg.max_seq_len -| (p_pos + 1);
                        const max_k_avail: usize = @min(rem_gen -| 1, rem_ctx -| 1);
                        const want_k: u32 = if (self.cfg.mtp_steps != .auto)
                            @min(mr.mw.block_size, @as(u32, @backingInt(self.cfg.mtp_steps)))
                        else
                            @min(mr.mw.block_size, capFitq2AutoDraftK(sl.spec_sched.stepSelectK(active_dec), mr.mw.is_fitq2, hasColdMoeExperts(self.w)));
                        const cap_k: usize = @min(max_k_avail, want_k);

                        if (cap_k >= 1) {
                            const greedy_req = util.sampling.isGreedy(sl.sampling);
                            const t_mtp0 = std.Io.Timestamp.now(self.rn.io, .awake);
                            var peer_kv_ptrs: [abi.HIX2_TP_MAX_WORLD]?*mtp_mod.MtpKvState = @splat(null);
                            var peer_emb_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                            var peer_head_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                            const n_ep_peers = mr.peers.len;
                            for (0..n_ep_peers) |pi| {
                                peer_kv_ptrs[pi] = if (sl.mtp_kv_peers[pi]) |*pk| pk else null;
                                peer_emb_vas[pi] = self.w_ranks[pi + 1].embed_va;
                                peer_head_vas[pi] = self.w_ranks[pi + 1].head_va;
                            }
                            const draft_out = try mr.draftBlockEx(
                                mk,
                                peer_kv_ptrs[0..n_ep_peers],
                                anchor_tok,
                                self.w.embed_va,
                                peer_emb_vas[0..n_ep_peers],
                                self.w.embed_is_bf16,
                                self.w.head_va,
                                peer_head_vas[0..n_ep_peers],
                                self.w.head_is_bf16,
                                sl.sampling,
                                &sl.draft_prng_state,
                                if (greedy_req) null else self.draft_logits_host,
                            );
                            const t_mtp1 = std.Io.Timestamp.now(self.rn.io, .awake);
                            var eff_k: usize = cap_k;
                            // Confidence-gated cutoff (keep >= 1 token so the speculative step always advances).
                            for (1..cap_k) |di| {
                                if (draft_out.confidences[di] < -1.5) {
                                    eff_k = di;
                                    break;
                                }
                            }

                            var verify_toks: [mtp_mod.MAX_DRAFT_BLOCK + 1]u32 = undefined;
                            var verify_argmax: [mtp_mod.MAX_DRAFT_BLOCK + 1]u32 = undefined;
                            verify_toks[0] = anchor_tok;
                            @memcpy(verify_toks[1 .. 1 + eff_k], draft_out.tokens[0..eff_k]);

                            const vocab_sz = self.w.mc.vocab_size;
                            const m_ver = eff_k + 1;
                            try self.rn.forwardVerifyStepWithAlpha(
                                &sl.kv,
                                verify_toks[0..m_ver],
                                @intCast(p_pos),
                                &sl.ngram,
                                if (greedy_req) null else self.verify_logits_host[0 .. m_ver * vocab_sz],
                                verify_argmax[0..m_ver],
                                sl.sampling.steer_alpha,
                            );
                            const t_mtp2 = std.Io.Timestamp.now(self.rn.io, .awake);

                            var n_acc: usize = 0;
                            var tail_tok: u32 = verify_argmax[0];
                            if (greedy_req) {
                                const vr = spec.driver.verifyGreedyPreds(draft_out.tokens[0..eff_k], verify_argmax[0..m_ver]);
                                n_acc = vr.n_accepted;
                                tail_tok = vr.bonus_or_fix_tok;
                            } else {
                                const top_k_u32: u32 = if (sl.sampling.top_k <= 0) 0 else @intCast(sl.sampling.top_k);
                                const vr = try spec.verifyStochasticF32WithScratch(
                                    self.allocator,
                                    &self.verify_scratch,
                                    draft_out.tokens[0..eff_k],
                                    self.draft_logits_host[0 .. eff_k * vocab_sz],
                                    self.verify_logits_host[0 .. m_ver * vocab_sz],
                                    vocab_sz,
                                    0.0,
                                    sl.sampling.temperature,
                                    top_k_u32,
                                    effectiveVerifyTopP(sl.sampling.top_p),
                                    &sl.prng_state,
                                );
                                n_acc = vr.n_accepted;
                                tail_tok = vr.bonus_or_fix_tok;
                            }
                            const trim = self.stopTrimAcceptedCount(sl, p_pos, draft_out.tokens[0..n_acc]);
                            const keep_acc = trim.keep_acc;
                            sl.spec_sched.observeRenewal(@intCast(n_acc), @intCast(eff_k));
                            self.total_mtp_drafted += eff_k;
                            self.total_mtp_accepted += n_acc;
                            self.total_mtp_verify_steps += 1;
                            self.total_decode_steps += keep_acc + 1;

                            const t_mtp2b = std.Io.Timestamp.now(self.rn.io, .awake);
                            if (keep_acc < eff_k) {
                                try self.rn.restoreVerifyBackup(&sl.kv, @intCast(p_pos), @intCast(keep_acc), @intCast(eff_k));
                                sl.ngram.truncate(p_pos + keep_acc + 1);
                            }
                            const t_mtp3 = std.Io.Timestamp.now(self.rn.io, .awake);
                            try mr.seedFromTapsEx(mk, peer_kv_ptrs[0..n_ep_peers], self.rn.rank_dspark_taps_va[0 .. n_ep_peers + 1], @intCast(keep_acc + 1), @intCast(p_pos));
                            const t_mtp4 = std.Io.Timestamp.now(self.rn.io, .awake);
                            if (self.rn.prof_phases or self.mtp_prof) {
                                const d_ms = @as(f64, @floatFromInt(t_mtp0.durationTo(t_mtp1).nanoseconds)) / 1.0e6;
                                const v_ms = @as(f64, @floatFromInt(t_mtp1.durationTo(t_mtp2).nanoseconds)) / 1.0e6;
                                const sv_ms = @as(f64, @floatFromInt(t_mtp2.durationTo(t_mtp2b).nanoseconds)) / 1.0e6;
                                const r_ms = @as(f64, @floatFromInt(t_mtp2b.durationTo(t_mtp3).nanoseconds)) / 1.0e6;
                                const s_ms = @as(f64, @floatFromInt(t_mtp3.durationTo(t_mtp4).nanoseconds)) / 1.0e6;
                                std.debug.print("[MTP-PROF step] draft={d:.2}ms verify={d:.2}ms ver_samp={d:.2}ms restore={d:.2}ms seed={d:.2}ms sum={d:.2}ms acc={d}/{d}\n", .{ d_ms, v_ms, sv_ms, r_ms, s_ms, d_ms + v_ms + sv_ms + r_ms + s_ms, keep_acc, eff_k });
                            }

                            sl.processed_pos = p_pos + keep_acc + 1;
                            self.rr_cursor = (idx + 1) % n;
                            for (0..n_acc) |ai| {
                                if (try self.emitSlotToken(sl, draft_out.tokens[ai], p_pos + ai + 1)) return true;
                            }
                            if (!trim.stopped_in_drafts) {
                                _ = try self.emitSlotToken(sl, tail_tok, p_pos + n_acc + 1);
                            }
                            return true;
                        }
                    }
                }
            }

            // Continuous batching for non-speculative decode turns: step all ready
            // non-speculative slots together in one weight sweep (up to verify_logits_cap).
            // Non-Metal strict zero-eager-decode mode stays single-slot on graph-backed forwardStep.
            const max_batch = if (self.rn.rcfg.enforce_zero_eager_decode and !self.rn.is_metal)
                1
            else
                @min(max_batch_slots, @min(self.rn.verify_logits_cap, self.cfg.max_chunk));
            var batch_idxs: [max_batch_slots]usize = undefined;
            var batch_refs: [max_batch_slots]ds41_runner.BatchSlotRef = undefined;
            var batch_toks: [max_batch_slots]u32 = undefined;
            var batch_greedy: [max_batch_slots]u32 = undefined;
            batch_idxs[0] = idx;
            batch_refs[0] = .{ .kv = &sl.kv, .start_pos = @intCast(p_pos), .ngram = &sl.ngram };
            batch_toks[0] = anchor_tok;
            var batch_len: usize = 1;
            var first_skipped_ready: ?usize = null;

            if (max_batch > 1) {
                for (off + 1..n) |off2| {
                    if (batch_len >= max_batch) break;
                    const idx2 = (self.rr_cursor + off2) % n;
                    const sl2 = &self.slots[idx2];
                    if (!slotReadyToDecode(sl2)) continue;
                    if (self.slotWillMtpVerify(sl2, active_dec)) {
                        if (first_skipped_ready == null) first_skipped_ready = idx2;
                        continue;
                    }
                    if (self.mtp_rt != null and self.cfg.mtp_steps == .auto) {
                        if (sl2.mtp_kv) |*mk2| {
                            if (slotMtpWindowReady(sl2, mk2)) _ = sl2.spec_sched.stepSelectK(active_dec);
                        }
                    }
                    batch_idxs[batch_len] = idx2;
                    batch_refs[batch_len] = .{
                        .kv = &sl2.kv,
                        .start_pos = @intCast(sl2.processed_pos),
                        .ngram = &sl2.ngram,
                    };
                    batch_toks[batch_len] = sl2.history.items[sl2.processed_pos];
                    batch_len += 1;
                }
            }

            if (batch_len == 1) {
                const greedy = try self.rn.forwardStepWithPrefetchAlpha(&sl.kv, &.{anchor_tok}, @intCast(p_pos), &sl.ngram, self.mtp_rt != null, null, sl.sampling.steer_alpha);
                sl.processed_pos = p_pos + 1;
                self.total_decode_steps += 1;
                if (self.mtp_rt) |*mr| {
                    if (sl.mtp_kv) |*mk| {
                        var peer_kv_ptrs: [abi.HIX2_TP_MAX_WORLD]?*mtp_mod.MtpKvState = @splat(null);
                        const n_ep_peers = mr.peers.len;
                        for (0..n_ep_peers) |pi| {
                            peer_kv_ptrs[pi] = if (sl.mtp_kv_peers[pi]) |*pk| pk else null;
                        }
                        try mr.seedFromTapsEx(mk, peer_kv_ptrs[0..n_ep_peers], self.rn.rank_dspark_taps_va[0 .. n_ep_peers + 1], 1, @intCast(p_pos));
                    }
                }

                const tok = try self.pickNextToken(sl, greedy);
                self.rr_cursor = (idx + 1) % n;
                _ = try self.emitSlotToken(sl, tok, p_pos + 1);
                return true;
            }

            var batch_alphas_buf: [max_batch_slots]?f32 = undefined;
            const batch_alphas: ?[]const ?f32 = if (self.rn.steer != null or self.rn.act_prog != null) blk_ba: {
                for (0..batch_len) |bi| {
                    batch_alphas_buf[bi] = self.slots[batch_idxs[bi]].sampling.steer_alpha;
                }
                break :blk_ba batch_alphas_buf[0..batch_len];
            } else null;
            var dec_sampling_ms: f64 = 0.0;
            const do_prof_d = self.rn.prof_phases;
            const t_d_sched0 = if (do_prof_d) std.Io.Timestamp.now(self.rn.io, .awake) else undefined;
            try self.rn.forwardBatchStepWithOptAlphas(
                batch_refs[0..batch_len],
                batch_toks[0..batch_len],
                batch_greedy[0..batch_len],
                self.mtp_rt != null,
                batch_alphas,
            );
            const t_d_after_fwd = if (do_prof_d) std.Io.Timestamp.now(self.rn.io, .awake) else undefined;
            for (0..batch_len) |bi| {
                const sl_b = &self.slots[batch_idxs[bi]];
                const pos_b = batch_refs[bi].start_pos;
                sl_b.processed_pos = pos_b + 1;
                self.total_decode_steps += 1;
                if (self.mtp_rt) |*mr| {
                    if (sl_b.mtp_kv) |*mk| {
                        var peer_kv_ptrs: [abi.HIX2_TP_MAX_WORLD]?*mtp_mod.MtpKvState = @splat(null);
                        var taps_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                        const n_ep_peers = mr.peers.len;
                        const tap_row_bytes: u64 = @as(u64, mk.taps_elems) * 4;
                        taps_vas[0] = self.rn.rank_dspark_taps_va[0] + @as(u64, bi) * tap_row_bytes;
                        for (0..n_ep_peers) |pi| {
                            peer_kv_ptrs[pi] = if (sl_b.mtp_kv_peers[pi]) |*pk| pk else null;
                            taps_vas[pi + 1] = self.rn.rank_dspark_taps_va[pi + 1] + @as(u64, bi) * tap_row_bytes;
                        }
                        try mr.seedFromTapsEx(mk, peer_kv_ptrs[0..n_ep_peers], taps_vas[0 .. n_ep_peers + 1], 1, pos_b);
                    }
                }
                const t_ds0 = if (do_prof_d) std.Io.Timestamp.now(self.rn.io, .awake) else undefined;
                const tok_b = try self.pickNextTokenAtRow(sl_b, batch_greedy[bi], bi);
                if (do_prof_d) dec_sampling_ms += @as(f64, @floatFromInt(t_ds0.durationTo(std.Io.Timestamp.now(self.rn.io, .awake)).nanoseconds)) / 1.0e6;
                _ = try self.emitSlotToken(sl_b, tok_b, pos_b + 1);
            }
            if (do_prof_d) {
                const fwd_ms = @as(f64, @floatFromInt(t_d_sched0.durationTo(t_d_after_fwd).nanoseconds)) / 1.0e6;
                std.debug.print(
                    "[DSV41-HOST-PROF m={d} pos={d} path={s}] engram_host={d:.2}ms fwd={d:.2}ms sampling={d:.2}ms d2h_sync={d:.2}ms\n",
                    .{ batch_len, batch_refs[0].start_pos, @tagName(self.rn.last_step_path), self.rn.last_engram_host_ms, fwd_ms, dec_sampling_ms, self.rn.last_d2h_sync_ms },
                );
            }
            self.rr_cursor = nextBatchCursor(n, first_skipped_ready, batch_idxs[batch_len - 1]);
            return true;
        }
        return false;
    }

    fn nextBatchCursor(n: usize, first_skipped_ready: ?usize, last_batched_idx: usize) usize {
        return first_skipped_ready orelse ((last_batched_idx + 1) % n);
    }

    pub fn effectiveCkptInterval(orig_prompt_len: usize, base_interval: usize) usize {
        if (base_interval == 0) return 0;
        if (orig_prompt_len <= 131_072) return @min(base_interval, @as(usize, 2048));
        return base_interval;
    }

    pub fn effectiveCkptIntervalForMode(
        orig_prompt_len: usize,
        base_interval: usize,
        max_chunk: u32,
        has_cold_moe_sweep: bool,
    ) usize {
        if (base_interval == 0) return 0;
        if (has_cold_moe_sweep) return @max(base_interval, @as(usize, max_chunk));
        return effectiveCkptInterval(orig_prompt_len, base_interval);
    }

    pub fn alignChunkToCheckpointForMode(
        start_pos: usize,
        chunk: usize,
        ckpt_interval: usize,
        max_chunk: u32,
        has_cold_moe_sweep: bool,
    ) usize {
        const aligned = alignChunkToCheckpoint(start_pos, chunk, ckpt_interval);
        if (has_cold_moe_sweep and aligned < @min(chunk, @as(usize, max_chunk))) return chunk;
        return aligned;
    }

    pub fn crossedCheckpointBoundary(start_pos: usize, end_pos: usize, ckpt_interval: usize) bool {
        if (ckpt_interval == 0 or end_pos <= start_pos) return false;
        return (start_pos / ckpt_interval) < (end_pos / ckpt_interval);
    }

    pub fn capFitq2AutoDraftK(auto_k: u32, is_fitq2_mtp: bool, has_cold_moe: bool) u32 {
        // Wave 1b: with #660 unbiased renewal EMA + m<=21 DecodeStage LoanCache active,
        // allow auto draft depth up to k=5 (m_ver=6) so high-acceptance bursts stop
        // saturating at acc=3/3 while renewal EMA scales k back down on hard tokens.
        if (is_fitq2_mtp and has_cold_moe) return @min(auto_k, 5);
        return auto_k;
    }

    pub fn hasColdMoeExperts(w: *const ds41_weights.DeepSeek41Weights) bool {
        if (w.has_offloaded_moe) return true;
        for (w.layers) |lay| {
            switch (lay.experts) {
                .fitq2 => |b| if (b.host_experts != 0 or b.cold_pages_va != 0) return true,
                else => {},
            }
        }
        return false;
    }

    fn stepPrefillTurn(self: *DeepSeek41Engine) !bool {
        const n = self.slots.len;
        for (0..n) |off| {
            const idx = (self.pf_cursor + off) % n;
            const sl = &self.slots[idx];
            if (!sl.in_use or sl.processed_pos >= sl.orig_prompt_len) continue;
            const do_prof_h = self.rn.prof_phases or self.rn.prof_prefill;
            const t_sched0 = if (do_prof_h) std.Io.Timestamp.now(self.rn.io, .awake) else undefined;
            const rem = sl.orig_prompt_len - sl.processed_pos;
            const has_dec = self.hasReadyDecode();
            // On RAM-offloaded MoE (FITQ2/HI2/TrellisMX) with actual cold experts in RAM, every
            // prefill chunk pays a fixed multi-second PCIe cold-expert sweep (~4.2s measured on
            // FITQ2 TP=4 35GiB RAM pool). Shrinking mixed chunks below max_chunk multiplies PCIe
            // sweeps and stalls total wall time by 4.3x (1221s vs ~285s on mixed_64k, 124s vs ~58s
            // on c4_shared_64k). Only shrink mixed chunks when all experts are resident in VRAM.
            const has_cold_moe_sweep = hasColdMoeExperts(self.rn.ranks[0].w) or hasColdMoeExperts(self.w);
            const eff_has_dec = has_dec and !has_cold_moe_sweep;
            const eff_ckpt_interval = effectiveCkptIntervalForMode(
                sl.orig_prompt_len,
                self.host_prefix_cache.ckpt_interval,
                self.cfg.max_chunk,
                has_cold_moe_sweep,
            );
            const save_ckpts = (self.prompt_tail == null and self.host_prefix_cache.max_bytes > 0 and !sl.kv.kv_ring_active and eff_ckpt_interval > 0);
            const max_span_sub: usize = self.rn.spanCap();
            // Reserve a full tail chunk for lossless DSpark window seeding when MTP is active.
            const mtp_win_keep: usize = if (self.mtp_rt) |*mr|
                @max(@as(usize, self.cfg.max_chunk), @as(usize, self.w.mc.sliding_window_size) +| mr.mw.block_size)
            else
                0;
            const span_rem = rem -| mtp_win_keep;
            const can_span = !has_dec and
                self.prompt_tail == null and
                max_span_sub >= 2 and
                self.rn.canSpanPrefill() and
                self.rn.resid_capture == null and
                span_rem >= @as(usize, self.cfg.max_chunk) * 2;
            var chunk: usize = 0;
            var use_span = false;
            if (can_span) {
                var span_toks = @min(span_rem, @as(usize, self.cfg.max_chunk) * max_span_sub);
                if (save_ckpts and rem > span_toks and span_toks >= eff_ckpt_interval) {
                    // Align end to a checkpoint boundary (never clamp back down to a single 2K chunk).
                    const aligned_end = ((sl.processed_pos + span_toks) / eff_ckpt_interval) * eff_ckpt_interval;
                    if (aligned_end > sl.processed_pos) {
                        span_toks = aligned_end - sl.processed_pos;
                    }
                }
                if (span_toks >= @as(usize, self.cfg.max_chunk) * 2) {
                    chunk = span_toks;
                    use_span = true;
                }
            }
            var use_approx_prefix = false;
            if (!use_span) {
                if (self.prompt_tail) |pt| {
                    chunk = pt.alignedChunk(rem, self.cfg.max_chunk, sl.cached_prompt_tokens);
                    use_approx_prefix = pt.canShorten(rem - chunk, sl.cached_prompt_tokens);
                } else {
                    chunk = computeAdaptivePrefillChunk(
                        rem,
                        self.cfg.max_chunk,
                        eff_has_dec,
                        self.prefill_ms_per_tok_ema,
                        MIXED_PREFILL_TARGET_MS,
                    );
                }
                if (save_ckpts) {
                    chunk = alignChunkToCheckpointForMode(sl.processed_pos, chunk, eff_ckpt_interval, self.cfg.max_chunk, has_cold_moe_sweep);
                }
            }
            const toks = sl.history.items[sl.processed_pos .. sl.processed_pos + chunk];
            const start_pos = sl.processed_pos;
            const next_pos = sl.processed_pos + chunk;
            const next_hint: ?ds41_runner.EngramPrefetchHint = if (!use_span and rem > chunk) blk_nh: {
                const raw_next = if (self.prompt_tail) |pt|
                    pt.alignedChunk(rem - chunk, self.cfg.max_chunk, sl.cached_prompt_tokens)
                else
                    computeAdaptivePrefillChunk(
                        rem - chunk,
                        self.cfg.max_chunk,
                        eff_has_dec,
                        self.prefill_ms_per_tok_ema,
                        MIXED_PREFILL_TARGET_MS,
                    );
                const next_chunk = if (save_ckpts)
                    alignChunkToCheckpointForMode(next_pos, raw_next, eff_ckpt_interval, self.cfg.max_chunk, has_cold_moe_sweep)
                else
                    raw_next;
                break :blk_nh .{
                    .tokens = sl.history.items[next_pos .. next_pos + next_chunk],
                    .start_pos = @intCast(next_pos),
                    .ngram_opt = &sl.ngram,
                };
            } else null;
            const cap_resid_here = (self.rn.resid_capture != null and next_pos == sl.orig_prompt_len);
            const t_pf0 = std.Io.Timestamp.now(self.rn.io, .awake);
            const sched_ms = if (do_prof_h) @as(f64, @floatFromInt(t_sched0.durationTo(t_pf0).nanoseconds)) / 1.0e6 else 0.0;
            const greedy: u32 = if (use_approx_prefix) blk_ap: {
                try self.rn.forwardPrefixStep(&sl.kv, toks, @intCast(start_pos), &sl.ngram, self.prompt_tail.?.prefix_layers, next_hint, sl.sampling.steer_alpha);
                break :blk_ap 0;
            } else if (use_span)
                try self.rn.forwardSpanStep(&sl.kv, toks, @intCast(start_pos), &sl.ngram, sl.sampling.steer_alpha)
            else
                try self.rn.forwardStepWithPrefetchOpts(&sl.kv, toks, @intCast(start_pos), &sl.ngram, self.mtp_rt != null, next_hint, sl.sampling.steer_alpha, cap_resid_here);
            if (use_span) {
                if (self.mtp_rt != null) sl.mtp_window_valid_from = next_pos;
            } else if (!use_approx_prefix) {
                if (self.mtp_rt) |*mr| {
                    if (sl.mtp_kv) |*mk| {
                        var peer_kv_ptrs: [abi.HIX2_TP_MAX_WORLD]?*mtp_mod.MtpKvState = @splat(null);
                        var taps_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                        const n_ep_peers = mr.peers.len;
                        const skip = seedPrefixSkip(self.prompt_tail != null, self.rn.ranks.len, chunk, self.w.mc.sliding_window_size);
                        const tap_off_bytes: u64 = @as(u64, skip) * @as(u64, mk.taps_elems) * 4;
                        taps_vas[0] = self.rn.rank_dspark_taps_va[0] + tap_off_bytes;
                        for (0..n_ep_peers) |pi| {
                            peer_kv_ptrs[pi] = if (sl.mtp_kv_peers[pi]) |*pk| pk else null;
                            taps_vas[pi + 1] = self.rn.rank_dspark_taps_va[pi + 1] + tap_off_bytes;
                        }
                        try mr.seedFromTapsEx(mk, peer_kv_ptrs[0..n_ep_peers], taps_vas[0 .. n_ep_peers + 1], @intCast(chunk - skip), @intCast(start_pos + skip));
                    }
                }
            }
            const t_pf1 = std.Io.Timestamp.now(self.rn.io, .awake);
            self.prefill_ms_per_tok_ema = updatePrefillMsPerTokEma(
                self.prefill_ms_per_tok_ema,
                t_pf0.durationTo(t_pf1).nanoseconds,
                chunk,
            );
            sl.processed_pos += chunk;
            self.total_prefill_tokens_computed += chunk;
            self.pf_cursor = (idx + 1) % n;

            var ckpt_d2h_ms: f64 = 0.0;
            var ckpt_d2h_bytes: usize = 0;
            var ckpt_failed = false;
            const hit_ckpt_boundary = if (eff_ckpt_interval == 0)
                false
            else if (has_cold_moe_sweep)
                crossedCheckpointBoundary(start_pos, sl.processed_pos, eff_ckpt_interval)
            else
                (sl.processed_pos % eff_ckpt_interval) == 0;
            if (save_ckpts and
                sl.processed_pos < sl.orig_prompt_len and
                hit_ckpt_boundary and
                sl.pending_ckpts.items.len < MAX_PENDING_PREFIX_CHECKPOINTS)
            {
                const est_ck_bytes = WindowCheckpoint.estimateBytes(&sl.kv);
                if (self.host_prefix_cache.reservePendingCheckpointBytes(self.allocator, est_ck_bytes, &sl.pending_ckpts)) {
                    const t_ck0 = if (do_prof_h) std.Io.Timestamp.now(self.rn.io, .awake) else undefined;
                    if (WindowCheckpoint.capture(self.allocator, self.device, &sl.kv, sl.processed_pos)) |ck| {
                        const ck_bytes = ck.total_bytes;
                        if (do_prof_h) {
                            ckpt_d2h_ms = @as(f64, @floatFromInt(t_ck0.durationTo(std.Io.Timestamp.now(self.rn.io, .awake)).nanoseconds)) / 1.0e6;
                            ckpt_d2h_bytes = ck_bytes;
                        }
                        if (sl.pending_ckpts.append(self.allocator, ck)) {
                            self.host_prefix_cache.pending_ckpt_bytes +|= ck_bytes;
                        } else |_| {
                            var tmp = ck;
                            tmp.deinit(self.allocator);
                        }
                    } else |_| {
                        if (do_prof_h) {
                            ckpt_d2h_ms = @as(f64, @floatFromInt(t_ck0.durationTo(std.Io.Timestamp.now(self.rn.io, .awake)).nanoseconds)) / 1.0e6;
                        }
                        ckpt_failed = true;
                    }
                }
            }

            var snap_d2h_ms: f64 = 0.0;
            var snap_d2h_bytes: usize = 0;
            var snap_failed = false;
            var sampling_ms: f64 = 0.0;
            if (sl.processed_pos == sl.orig_prompt_len) {
                const snap_res = self.maybeSnapshotSlot(sl, null);
                snap_d2h_ms = snap_res.ms;
                snap_d2h_bytes = snap_res.bytes;
                snap_failed = snap_res.failed;
                if (sl.sampling.max_tokens == 0) {
                    sl.generated_count = 0;
                    try self.finishSlot(sl, null, "length");
                } else {
                    const t_s0 = if (do_prof_h) std.Io.Timestamp.now(self.rn.io, .awake) else undefined;
                    const tok = try self.pickNextToken(sl, greedy);
                    if (do_prof_h) sampling_ms = @as(f64, @floatFromInt(t_s0.durationTo(std.Io.Timestamp.now(self.rn.io, .awake)).nanoseconds)) / 1.0e6;
                    sl.generated_count = 0;
                    _ = try self.emitSlotToken(sl, tok, sl.processed_pos);
                }
            }
            if (do_prof_h) {
                const ckpt_tag: []const u8 = if (ckpt_failed) ", FAILED" else "";
                const snap_tag: []const u8 = if (snap_failed) ", FAILED" else "";
                std.debug.print(
                    "[DSV41-HOST-PROF m={d} pos={d} path={s}] engram_host={d:.2}ms ckpt_d2h={d:.2}ms ({d:.1}MB{s}) snap_d2h={d:.2}ms ({d:.1}MB{s}) sampling={d:.2}ms d2h_sync={d:.2}ms sched={d:.2}ms\n",
                    .{
                        chunk,
                        start_pos,
                        @tagName(self.rn.last_step_path),
                        self.rn.last_engram_host_ms,
                        ckpt_d2h_ms,
                        @as(f64, @floatFromInt(ckpt_d2h_bytes)) / (1024.0 * 1024.0),
                        ckpt_tag,
                        snap_d2h_ms,
                        @as(f64, @floatFromInt(snap_d2h_bytes)) / (1024.0 * 1024.0),
                        snap_tag,
                        sampling_ms,
                        self.rn.last_d2h_sync_ms,
                        sched_ms,
                    },
                );
            }
            return true;
        }
        return false;
    }

    pub fn step(self: *DeepSeek41Engine) !bool {
        try self.admitWaiting();

        // Alternate prefill and decode turns when both exist so queued short requests
        // cannot starve active decode slots or other prefill slots.
        if (self.last_step_was_prefill) {
            if (try self.stepDecodeTurn()) {
                self.last_step_was_prefill = false;
                return true;
            }
            if (try self.stepPrefillTurn()) {
                self.last_step_was_prefill = true;
                return true;
            }
        } else {
            if (try self.stepPrefillTurn()) {
                self.last_step_was_prefill = true;
                return true;
            }
            if (try self.stepDecodeTurn()) {
                self.last_step_was_prefill = false;
                return true;
            }
        }

        return false;
    }

    pub fn takeDeltas(self: *DeepSeek41Engine, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const out = try allocator.dupe(backend_mod.TokenDelta, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return out;
    }

    pub fn hasActiveWork(self: *const DeepSeek41Engine) bool {
        if (self.waiting.items.len > 0) return true;
        for (self.slots) |sl| {
            if (sl.in_use) return true;
        }
        return false;
    }

    pub fn snapshotMetrics(self: *const DeepSeek41Engine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) active += 1;
        }
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = @intCast(self.w_ranks.len),
            .total_radix_hits = self.total_radix_hits,
            .total_prefill_tokens_saved = self.total_prefill_tokens_saved,
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_megakernel_steps = self.rn.total_megakernel_steps,
            .total_spec_steps = self.total_mtp_verify_steps,
            .total_spec_proposed = self.total_mtp_drafted,
            .total_spec_accepted = self.total_mtp_accepted,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
        };
    }

    pub fn modelInfo(self: *const DeepSeek41Engine) backend_mod.ModelInfo {
        return .{
            .arch = .deepseek41,
            .quant_format = self.w.mc.quant_format,
            .chat_template = .deepseek41,
            .vocab_size = self.w.mc.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .is_real_weights = true,
            .eos_token_ids = self.eos.ids,
            .eos_token_count = self.eos.count,
            .moe_topk_active = self.w.mc.num_experts_per_tok,
            .moe_topk_trained = self.w.mc.num_experts_per_tok,
        };
    }

    pub fn clearRadixCache(self: *DeepSeek41Engine) void {
        self.host_prefix_cache.clear(self.allocator);
        for (self.slots) |*sl| {
            if (!sl.in_use) {
                sl.processed_pos = 0;
                sl.steer_cache_salt = 0;
                sl.mtp_window_valid_from = 0;
                self.clearSlotPendingCkpts(sl);
                sl.ngram.reset();
                resetSlotMtpKv(sl);
                sl.history.clearRetainingCapacity();
            }
        }
    }

    pub fn numMlaLayers(self: *const DeepSeek41Engine) usize {
        if (self.rn.ranks.len == 0) return 0;
        return self.w.layers.len;
    }

    pub fn numQHeads(self: *const DeepSeek41Engine) usize {
        return self.w.mc.num_attention_heads;
    }

    pub fn loadSpotlightKernels(self: *DeepSeek41Engine, io: std.Io, hsaco_dir: []const u8) !void {
        if (self.rn.is_metal or self.rn.ranks.len == 0) return error.SpotlightNotSupported;
        var loaded: [abi.HIX2_TP_MAX_WORLD]?SpotlightMlaKernels = @splat(null);
        for (self.rn.ranks, 0..) |rk, ri| {
            loaded[ri] = try loadSpotlightMlaKernelsForDev(
                self.allocator,
                io,
                self.device,
                hsaco_dir,
                rk.dev_idx,
            );
        }
        self.spotlight_k = loaded;
    }

    pub fn setSpotlightHead(self: *DeepSeek41Engine, sh: spotlight_head_mod.SpotlightHead) !void {
        try validateSpotlightHeadShape(&sh, self.numMlaLayers(), self.numQHeads());
        if (self.spotlight_head) |*old| old.deinit();
        self.spotlight_head = sh;
    }

    pub fn loadSpotlightHead(self: *DeepSeek41Engine, io: std.Io, path: []const u8) !void {
        const sh = try spotlight_head_mod.SpotlightHead.loadFromFileForShape(
            self.allocator,
            io,
            path,
            self.numMlaLayers(),
            self.numQHeads(),
        );
        errdefer {
            var tmp = sh;
            tmp.deinit();
        }
        try self.setSpotlightHead(sh);
    }

    pub fn loadSpotlightHeadFromSlice(self: *DeepSeek41Engine, data: []const u8) !void {
        const sh = try spotlight_head_mod.SpotlightHead.loadFromSliceForShape(
            self.allocator,
            data,
            self.numMlaLayers(),
            self.numQHeads(),
        );
        errdefer {
            var tmp = sh;
            tmp.deinit();
        }
        try self.setSpotlightHead(sh);
    }

    pub fn supportsSpotlight(self: *const DeepSeek41Engine) bool {
        if (self.rn.is_metal or self.rn.ranks.len == 0) return false;
        const n_layers = self.numMlaLayers();
        const n_q = self.numQHeads();
        if (n_layers == 0 or n_q == 0) return false;
        const hd = self.w.mc.head_dim;
        if (hd == 0 or hd > 512 or (hd & 3) != 0) return false;
        if (self.w.mc.qk_rope_head_dim > hd) return false;
        if (self.slots.len > 0 and (self.slots[0].kv.main_kv_is_i8 or self.slots[0].kv.main_kv_is_rkv) and (hd & 31) != 0) return false;
        if (self.slots.len > 0 and self.slots[0].kv.main_kv_is_rkv) return false;
        for (0..self.rn.ranks.len) |ri| {
            if (self.spotlight_k[ri] == null) return false;
        }
        return true;
    }

    pub fn spotlightSidecarNeedsPerHead(
        use_sidecar: bool,
        mlp_hidden: usize,
        num_lines: usize,
        ctx_len: usize,
        max_seq_len: usize,
    ) bool {
        return use_sidecar and mlp_hidden > 0 and num_lines > 0 and ctx_len <= max_seq_len;
    }

    pub fn validateSpotlightRequest(self: *const DeepSeek41Engine, req: backend_mod.SpotlightRequest) !void {
        if (self.spotlight_head) |*sh| {
            try validateSpotlightHeadShape(sh, self.numMlaLayers(), self.numQHeads());
        }
        const prefix_len = req.prefix_tokens.len;
        if (prefix_len == 0 or req.queries.len == 0 or
            req.ctx_tok_end <= req.ctx_tok_start or
            req.ctx_tok_end > prefix_len or
            req.heads.len > backend_mod.MAX_SPOTLIGHT_HEADS)
        {
            return error.InvalidSpotlightRequest;
        }
        const max_seq = self.cfg.max_seq_len;
        for (req.queries) |qr| {
            const q_end = qr.resolvedEnd();
            if (qr.tokens.len == 0 or qr.probe_start >= q_end or q_end > qr.tokens.len or
                prefix_len + qr.tokens.len > max_seq)
            {
                return error.InvalidSpotlightRequest;
            }
        }
        const ctx_len = req.ctx_tok_end - req.ctx_tok_start;
        if (self.spotlight_head != null and req.heads.len == 0) {
            try self.spotlight_head.?.validateContextLimitForMaxSeq(ctx_len, req.num_lines, max_seq);
        }
        const sidecar_mlp = if (self.spotlight_head) |*sh|
            spotlightSidecarNeedsPerHead(req.heads.len == 0, sh.mlp_hidden, req.num_lines, ctx_len, max_seq)
        else
            false;
        if (req.per_head or sidecar_mlp) {
            const n_layers = self.numMlaLayers();
            const n_heads_loc: usize = self.w.tp_plan.n_heads_local;
            const per_rank_elems = std.math.mul(usize, n_layers * n_heads_loc, ctx_len) catch return error.InvalidSpotlightRequest;
            const per_rank_bytes = std.math.mul(usize, per_rank_elems, @sizeOf(f32)) catch return error.InvalidSpotlightRequest;
            if (per_rank_bytes > spotlight_head_mod.MAX_SPOTLIGHT_PER_HEAD_BYTES) {
                return error.InvalidSpotlightRequest;
            }
            if (sidecar_mlp or (req.per_head and self.spotlight_head != null and req.heads.len == 0 and req.num_lines > 0)) {
                const n_q = self.numQHeads();
                const stitched_elems = std.math.mul(usize, n_layers * n_q, ctx_len) catch return error.InvalidSpotlightRequest;
                const stitched_bytes = std.math.mul(usize, stitched_elems, @sizeOf(f32)) catch return error.InvalidSpotlightRequest;
                if (stitched_bytes > spotlight_head_mod.MAX_SPOTLIGHT_PER_HEAD_BYTES) {
                    return error.InvalidSpotlightRequest;
                }
            }
            if (req.per_head and (ctx_len > backend_mod.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS or req.queries.len > 1)) {
                return error.InvalidSpotlightRequest;
            }
        }
    }

    const PrefixKvSnapshot = struct {
        n_ranks: usize = 0,
        win_bytes: usize = 0,
        partial_row_bytes: usize = 0,
        n_partial_owners: usize = 0,
        partial_owners: [16]u8 = @splat(0),
        win_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null),
        partial_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null),

        fn deinit(self: *@This(), device: hal.DeviceHAL) void {
            for (0..self.n_ranks) |ri| {
                if (self.win_bufs[ri]) |b| device.freeMem(b);
                if (self.partial_bufs[ri]) |b| device.freeMem(b);
            }
            self.* = .{};
        }

        fn estimateBytes(kv: *const ds41_runner.KvState) usize {
            const win_bytes: usize = @as(usize, kv.n_layers) * @as(usize, kv.window_cap) * @as(usize, kv.kv_stride_elems) * 2;
            const part_bytes: usize = @as(usize, 2) * @as(usize, kv.kv_stride_elems) * 2;
            const n_owners = @min(kv.n_owners, 16);
            var per_rank: usize = win_bytes;
            if (kv.n_ranks > 0) {
                const rkv0 = &kv.ranks[0];
                for (0..n_owners) |oi| {
                    if (rkv0.owner_ratios[oi] > 1 and rkv0.partial_kv_vas[oi] != 0 and rkv0.partial_gate_vas[oi] != 0) {
                        per_rank +|= part_bytes *| 2;
                    }
                }
            }
            return per_rank *| kv.n_ranks;
        }

        fn capture(
            self: *@This(),
            device: hal.DeviceHAL,
            ranks: []const ds41_runner.RankState,
            kv: *const ds41_runner.KvState,
        ) !void {
            std.debug.assert(ranks.len <= abi.HIX2_TP_MAX_WORLD);
            self.n_ranks = ranks.len;
            const win_bytes_u64 = @as(u64, kv.n_layers) * @as(u64, kv.window_cap) * @as(u64, kv.kv_stride_elems) * 2;
            self.win_bytes = std.math.cast(usize, win_bytes_u64) orelse return error.InvalidSpotlightRequest;
            const part_bytes_u64 = @as(u64, 2) * @as(u64, kv.kv_stride_elems) * 2;
            self.partial_row_bytes = std.math.cast(usize, part_bytes_u64) orelse return error.InvalidSpotlightRequest;

            self.n_partial_owners = 0;
            const n_owners = @min(kv.n_owners, 16);
            if (ranks.len > 0 and self.partial_row_bytes > 0) {
                const rkv0 = &kv.ranks[0];
                for (0..n_owners) |oi| {
                    if (rkv0.owner_ratios[oi] > 1 and rkv0.partial_kv_vas[oi] != 0 and rkv0.partial_gate_vas[oi] != 0) {
                        self.partial_owners[self.n_partial_owners] = @intCast(oi);
                        self.n_partial_owners += 1;
                    }
                }
            }
            const total_partial_bytes = std.math.mul(usize, self.n_partial_owners, 2 * self.partial_row_bytes) catch return error.InvalidSpotlightRequest;

            for (ranks, 0..) |rk, ri| {
                const rkv = &kv.ranks[ri];
                if (self.win_bytes > 0 and rkv.window_va != 0) {
                    const wb = try device.allocMem(rk.dev_idx, self.win_bytes, .device_cached);
                    self.win_bufs[ri] = wb;
                    try device.submitCopyAsync(rk.q, wb.va, rkv.window_va, self.win_bytes, null);
                }
                if (total_partial_bytes > 0) {
                    const pb = try device.allocMem(rk.dev_idx, total_partial_bytes, .device_cached);
                    self.partial_bufs[ri] = pb;
                    for (0..self.n_partial_owners) |pi| {
                        const oi: usize = self.partial_owners[pi];
                        const off = @as(u64, pi) * 2 * @as(u64, self.partial_row_bytes);
                        try device.submitCopyAsync(rk.q, pb.va + off, rkv.partial_kv_vas[oi], self.partial_row_bytes, null);
                        try device.submitCopyAsync(rk.q, pb.va + off + self.partial_row_bytes, rkv.partial_gate_vas[oi], self.partial_row_bytes, null);
                    }
                }
            }
        }

        fn restore(
            self: *const @This(),
            device: hal.DeviceHAL,
            ranks: []const ds41_runner.RankState,
            kv: *const ds41_runner.KvState,
        ) !void {
            for (ranks, 0..) |rk, ri| {
                const rkv = &kv.ranks[ri];
                if (self.win_bufs[ri]) |wb| {
                    try device.submitCopyAsync(rk.q, rkv.window_va, wb.va, self.win_bytes, null);
                }
                if (self.partial_bufs[ri]) |pb| {
                    for (0..self.n_partial_owners) |pi| {
                        const oi: usize = self.partial_owners[pi];
                        const off = @as(u64, pi) * 2 * @as(u64, self.partial_row_bytes);
                        try device.submitCopyAsync(rk.q, rkv.partial_kv_vas[oi], pb.va + off, self.partial_row_bytes, null);
                        try device.submitCopyAsync(rk.q, rkv.partial_gate_vas[oi], pb.va + off + self.partial_row_bytes, self.partial_row_bytes, null);
                    }
                }
            }
        }
    };

    const SpotlightCaptureCtx = struct {
        eng: *DeepSeek41Engine,
        ctx_start: u32,
        ctx_len: u32,
        inv_q_total: f32,
        per_head: bool,
        n_q_heads: usize,
        n_heads_loc: usize,
        lse_vas: []const u64,
        out_vas: []const u64,
        hw_vas: []const u64,
        inv_temp_vas: []const u64,
        layer_active: []const bool,

        fn onMla(ctx_ptr: *anyopaque, q_handle: hal.QueueHandle, args: ds41_runner.SpotlightMlaArgs) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            if (args.layer_idx >= self.layer_active.len or !self.layer_active[args.layer_idx]) return;
            const sk = self.eng.spotlight_k[args.rank] orelse return error.SpotlightNotSupported;
            if (args.n_heads_loc == 0 or args.q_m == 0) return;

            const head_off_elems: u64 = @as(u64, args.layer_idx) * self.n_q_heads +
                @as(u64, args.rank) * self.n_heads_loc;
            const head_w_va: u64 = if (!self.per_head and self.hw_vas[args.rank] != 0)
                self.hw_vas[args.rank] + head_off_elems * @sizeOf(f32)
            else
                0;
            const inv_t_va: u64 = if (self.inv_temp_vas[args.rank] != 0)
                self.inv_temp_vas[args.rank] + head_off_elems * @sizeOf(f32)
            else
                0;

            const out_layer_off_elems: u64 = if (self.per_head)
                @as(u64, args.layer_idx) * self.n_heads_loc * self.ctx_len
            else
                0;
            const out_scores_va: u64 = self.out_vas[args.rank] + out_layer_off_elems * @sizeOf(f32);

            const mla_args = abi.Hix2Ds41SpotlightMlaArgs{
                .q_va = args.q_va,
                .window_va = args.window_va,
                .recent_kv_va = args.recent_kv_va,
                .main_kv_va = args.main_kv_va,
                .selected_va = args.selected_va,
                .res_va = args.res_va,
                .sink_va = args.sink_va,
                .lse_l2_va = self.lse_vas[args.rank],
                .head_weights_va = head_w_va,
                .head_inv_temps_va = inv_t_va,
                .out_scores_va = out_scores_va,
                .n_heads = args.n_heads_loc,
                .head_dim = args.head_dim,
                .rope_dim = args.rope_dim,
                .window_cap = args.window_cap,
                .ratio = args.ratio,
                .selected_k = args.selected_k,
                .selected_stride = args.selected_stride,
                .n_rows = args.n_rows,
                .n_slots = args.n_slots,
                .kv_mode = if (args.main_kv_is_i8)
                    SPOTLIGHT_MLA_KV_INT8_G32
                else
                    SPOTLIGHT_MLA_KV_FP16,
                .q_m = args.q_m,
                .q_pos_start = args.q_pos_start,
                .recent_pos_start = args.recent_pos_start,
                .ctx_start = self.ctx_start,
                .ctx_len = self.ctx_len,
                .attn_scale = 0.0,
                .inv_q_total = self.inv_q_total,
                .pad0 = 0,
            };

            const ka = std.mem.asBytes(&mla_args);
            try self.eng.device.submitKernelEx(
                q_handle,
                sk.lse_f16,
                .{ args.q_m, args.n_heads_loc, 1 },
                .{ 32, 1, 1 },
                0,
                ka,
                null,
                .{ .barrier = true, .flush_doorbell = false },
            );
            try self.eng.device.submitKernelEx(
                q_handle,
                sk.accum_f16,
                .{ self.ctx_len, if (head_w_va != 0) 1 else args.n_heads_loc, 1 },
                .{ 32, 1, 1 },
                0,
                ka,
                null,
                .{ .barrier = true, .flush_doorbell = false },
            );
        }
    };

    pub fn spotlightScore(
        self: *DeepSeek41Engine,
        allocator: std.mem.Allocator,
        req: backend_mod.SpotlightRequest,
    ) anyerror!backend_mod.SpotlightResult {
        if (self.hasActiveWork()) return error.EngineBusy;
        if (!self.supportsSpotlight()) return error.SpotlightNotSupported;
        try self.validateSpotlightRequest(req);

        const n_ranks = self.rn.ranks.len;
        const n_layers = self.numMlaLayers();
        const n_q = self.numQHeads();
        const n_heads_loc: usize = self.w.tp_plan.n_heads_local;
        const n_total_heads = n_layers * n_q;
        const prefix_len = req.prefix_tokens.len;
        const ctx_start: u32 = @intCast(req.ctx_tok_start);
        const ctx_len: u32 = @intCast(req.ctx_tok_end - req.ctx_tok_start);
        const use_sidecar = (self.spotlight_head != null and req.heads.len == 0);
        const sidecar_mlp = if (use_sidecar)
            spotlightSidecarNeedsPerHead(true, self.spotlight_head.?.mlp_hidden, req.num_lines, ctx_len, self.cfg.max_seq_len)
        else
            false;
        const capture_per_head = req.per_head or sidecar_mlp;

        const layer_active = try allocator.alloc(bool, n_layers);
        defer allocator.free(layer_active);
        @memset(layer_active, false);

        const flat_weights = try allocator.alloc(f32, n_total_heads);
        defer allocator.free(flat_weights);
        @memset(flat_weights, 0.0);

        if (req.heads.len > 0) {
            const sub_by_layer = try allocator.alloc(?usize, n_layers);
            defer allocator.free(sub_by_layer);
            for (0..n_layers) |li| sub_by_layer[li] = li;
            try backend_mod.normalizeSpotlightHeadWeights(
                allocator,
                req.heads,
                sub_by_layer,
                n_layers,
                n_q,
                flat_weights,
            );
            for (0..n_layers) |li| {
                const src = flat_weights[li * n_q ..][0..n_q];
                var active = capture_per_head;
                for (src) |w| {
                    if (w != 0.0) active = true;
                }
                layer_active[li] = active;
            }
        } else if (use_sidecar) {
            const sh = self.spotlight_head.?;
            @memcpy(flat_weights, sh.head_weights[0..n_total_heads]);
            @memset(layer_active, true);
        } else {
            const first_li: usize = switch (req.thinking) {
                .low => n_layers - @max(@as(usize, 1), n_layers / 3),
                .med => n_layers / 2,
                .high, .max => 0,
            };
            const active_layers = n_layers - first_li;
            const uniform_w: f32 = 1.0 / @as(f32, @floatFromInt(active_layers * n_q));
            for (first_li..n_layers) |li| {
                @memset(flat_weights[li * n_q ..][0..n_q], uniform_w);
                layer_active[li] = true;
            }
            if (capture_per_head) @memset(layer_active, true);
        }

        const out_elems_per_rank = if (capture_per_head)
            std.math.mul(usize, n_layers * n_heads_loc, ctx_len) catch return error.InvalidSpotlightRequest
        else
            ctx_len;
        const out_bytes_per_rank = std.math.mul(usize, out_elems_per_rank, @sizeOf(f32)) catch return error.InvalidSpotlightRequest;
        const lse_bytes_per_rank = std.math.mul(usize, @as(usize, self.cfg.max_chunk) * n_heads_loc, @sizeOf(f32)) catch return error.InvalidSpotlightRequest;

        var gpu_idle = true;
        var lse_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        var out_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        var hw_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        var inv_t_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        var prefix_snap: PrefixKvSnapshot = .{};
        var lse_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var hw_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var inv_temp_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var out_ptrs: [abi.HIX2_TP_MAX_WORLD][*]f32 = undefined;
        var out_raw_ptrs: [abi.HIX2_TP_MAX_WORLD][]u8 = undefined;

        defer if (gpu_idle) {
            prefix_snap.deinit(self.device);
            for (0..n_ranks) |ri| {
                if (lse_bufs[ri]) |b| self.device.freeMem(b);
                if (out_bufs[ri]) |b| self.device.freeMem(b);
                if (hw_bufs[ri]) |b| self.device.freeMem(b);
                if (inv_t_bufs[ri]) |b| self.device.freeMem(b);
            }
        };

        const want_inv_temps = use_sidecar and self.spotlight_head.?.has_nonunit_temps;
        for (self.rn.ranks, 0..) |rk, ri| {
            const lb = try self.device.allocMem(rk.dev_idx, lse_bytes_per_rank, .host_pinned);
            lse_bufs[ri] = lb;
            lse_vas[ri] = lb.va;

            const ob = try self.device.allocMem(rk.dev_idx, out_bytes_per_rank, .host_pinned);
            out_bufs[ri] = ob;
            out_vas[ri] = ob.va;
            const oh = ob.host_ptr orelse return error.OutOfMemory;
            out_raw_ptrs[ri] = oh[0..out_bytes_per_rank];
            out_ptrs[ri] = @ptrCast(@alignCast(oh));

            if (!capture_per_head) {
                const hb = try self.device.allocMem(rk.dev_idx, n_total_heads * @sizeOf(f32), .host_pinned);
                hw_bufs[ri] = hb;
                hw_vas[ri] = hb.va;
                const hh = hb.host_ptr orelse return error.OutOfMemory;
                const hf: [*]f32 = @ptrCast(@alignCast(hh));
                @memcpy(hf[0..n_total_heads], flat_weights);
            }
            if (want_inv_temps) {
                const ib = try self.device.allocMem(rk.dev_idx, n_total_heads * @sizeOf(f32), .host_pinned);
                inv_t_bufs[ri] = ib;
                inv_temp_vas[ri] = ib.va;
                const ih = ib.host_ptr orelse return error.OutOfMemory;
                const itf: [*]f32 = @ptrCast(@alignCast(ih));
                @memcpy(itf[0..n_total_heads], self.spotlight_head.?.head_inv_temps[0..n_total_heads]);
            }
        }

        const sl = &self.slots[0];
        self.rn.spotlight = null;
        defer self.rn.spotlight = null;
        defer if (gpu_idle) {
            var reset_ok = true;
            for (0..n_ranks) |ri| {
                if (sl.kv.ranks[ri].kv_stream) |*ks| {
                    ks.resetAll() catch {
                        reset_ok = false;
                    };
                }
            }
            if (reset_ok) {
                sl.processed_pos = 0;
                sl.ngram.reset();
                sl.history.clearRetainingCapacity();
            }
        };
        errdefer {
            if (n_ranks > 1) {
                self.rn.syncAll() catch {
                    gpu_idle = false;
                };
            } else {
                const rk0 = &self.rn.ranks[0];
                if (self.device.submitBarrier(rk0.q, &.{}, rk0.sig_ptr)) |_| {
                    self.device.waitSignal(rk0.q, rk0.sig_ptr, 60_000_000_000) catch {
                        gpu_idle = false;
                    };
                } else |_| {
                    gpu_idle = false;
                }
            }
        }

        var cap = SpotlightCaptureCtx{
            .eng = self,
            .ctx_start = ctx_start,
            .ctx_len = ctx_len,
            .inv_q_total = 1.0,
            .per_head = capture_per_head,
            .n_q_heads = n_q,
            .n_heads_loc = n_heads_loc,
            .lse_vas = lse_vas[0..n_ranks],
            .out_vas = out_vas[0..n_ranks],
            .hw_vas = hw_vas[0..n_ranks],
            .inv_temp_vas = inv_temp_vas[0..n_ranks],
            .layer_active = layer_active,
        };

        const q_scores = try allocator.alloc(backend_mod.SpotlightQueryScores, req.queries.len);
        var q_done: usize = 0;
        errdefer {
            for (q_scores[0..q_done]) |qs| {
                allocator.free(qs.token_scores);
                if (qs.line_scores.len > 0) allocator.free(qs.line_scores);
                for (qs.head_scores) |hs| allocator.free(hs.token_scores);
                if (qs.head_scores.len > 0) allocator.free(qs.head_scores);
            }
            allocator.free(q_scores);
        }

        // Scratch for stitching TP-sharded per-head buffers into `[n_layers * n_q, ctx_len]`.
        const stitched_per_head: []f32 = if (capture_per_head and !req.per_head and use_sidecar)
            try allocator.alloc(f32, std.math.mul(usize, n_total_heads, ctx_len) catch return error.InvalidSpotlightRequest)
        else
            &.{};
        defer if (stitched_per_head.len > 0) allocator.free(stitched_per_head);

        // Prefill the shared prefix once and snapshot mutable sliding-window / partial-pair KV
        // buffers when evaluating multiple query suffixes (compressed rows < prefix_len / ratio
        // are append-only and remain intact across suffixes).
        self.rn.spotlight = null;
        sl.processed_pos = 0;
        sl.ngram.reset();
        for (0..n_ranks) |ri| {
            if (sl.kv.ranks[ri].kv_stream) |*ks| {
                try ks.resetAll();
            }
        }
        const prefix_capture_taps = (self.rn.dspark_taps_va != 0);
        var ppos: usize = 0;
        while (ppos < prefix_len) {
            const chunk = @min(@as(usize, self.cfg.max_chunk), prefix_len - ppos);
            _ = try self.rn.forwardStep(
                &sl.kv,
                req.prefix_tokens[ppos .. ppos + chunk],
                @intCast(ppos),
                &sl.ngram,
                prefix_capture_taps,
            );
            ppos += chunk;
            self.total_prefill_tokens_computed += chunk;
        }

        const reuse_prefix = (req.queries.len > 1 and prefix_len > 0);
        const prefix_ngram_hist: []i32 = if (reuse_prefix)
            try allocator.dupe(i32, sl.ngram.history.items)
        else
            &.{};
        defer if (prefix_ngram_hist.len > 0) allocator.free(prefix_ngram_hist);
        if (reuse_prefix) {
            try prefix_snap.capture(self.device, self.rn.ranks, &sl.kv);
            try self.rn.syncAll();
        }

        for (req.queries, 0..) |q_item, qi| {
            self.rn.spotlight = null;
            if (qi > 0) {
                sl.ngram.reset();
                if (reuse_prefix and prefix_ngram_hist.len > 0) {
                    try sl.ngram.history.appendSlice(sl.ngram.allocator, prefix_ngram_hist);
                }
                for (0..n_ranks) |ri| {
                    if (sl.kv.ranks[ri].kv_stream) |*ks| {
                        try ks.resetAll();
                    }
                }
                if (reuse_prefix) {
                    try prefix_snap.restore(self.device, self.rn.ranks, &sl.kv);
                    try self.rn.syncAll();
                }
            }

            for (0..n_ranks) |ri| @memset(out_raw_ptrs[ri], 0);
            const q_end = q_item.resolvedEnd();
            cap.inv_q_total = 1.0 / @as(f32, @floatFromInt(q_end - q_item.probe_start));
            self.rn.spotlight = .{
                .ctx = &cap,
                .query_start = @intCast(prefix_len + q_item.probe_start),
                .query_end = @intCast(prefix_len + q_end),
                .onMla = SpotlightCaptureCtx.onMla,
            };

            var q_off: usize = 0;
            while (q_off < q_item.tokens.len) {
                const chunk = @min(@as(usize, self.cfg.max_chunk), q_item.tokens.len - q_off);
                _ = try self.rn.forwardStep(
                    &sl.kv,
                    q_item.tokens[q_off .. q_off + chunk],
                    @intCast(prefix_len + q_off),
                    &sl.ngram,
                    false,
                );
                q_off += chunk;
                self.total_prefill_tokens_computed += chunk;
            }
            self.rn.spotlight = null;

            if (capture_per_head and !req.per_head and use_sidecar) {
                for (0..n_layers) |li| {
                    for (0..n_ranks) |ri| {
                        for (0..n_heads_loc) |hl| {
                            const h_glob = ri * n_heads_loc + hl;
                            const src_off = (li * n_heads_loc + hl) * ctx_len;
                            const dst_off = (li * n_q + h_glob) * ctx_len;
                            @memcpy(
                                stitched_per_head[dst_off .. dst_off + ctx_len],
                                out_ptrs[ri][src_off .. src_off + ctx_len],
                            );
                        }
                    }
                }
                const sh = &self.spotlight_head.?;
                const scored = try sh.scoreTokensAndLines(
                    allocator,
                    stitched_per_head,
                    ctx_len,
                    req.num_lines,
                    req.line_entries,
                    req.line_weights,
                );
                q_scores[qi] = .{ .token_scores = scored.token_scores, .line_scores = scored.line_scores };
            } else if (req.per_head) {
                var token_scores = try allocator.alloc(f32, ctx_len);
                errdefer allocator.free(token_scores);
                @memset(token_scores, 0.0);
                const head_scores = try allocator.alloc(backend_mod.SpotlightHeadScores, n_total_heads);
                var h_done: usize = 0;
                errdefer {
                    for (head_scores[0..h_done]) |hs| allocator.free(hs.token_scores);
                    allocator.free(head_scores);
                }
                const full_tmp: []f32 = if (use_sidecar and req.num_lines > 0)
                    try allocator.alloc(f32, std.math.mul(usize, n_total_heads, ctx_len) catch return error.InvalidSpotlightRequest)
                else
                    &.{};
                defer if (full_tmp.len > 0) allocator.free(full_tmp);

                for (0..n_layers) |li| {
                    for (0..n_ranks) |ri| {
                        for (0..n_heads_loc) |hl| {
                            const h_glob = ri * n_heads_loc + hl;
                            const src_off = (li * n_heads_loc + hl) * ctx_len;
                            const h_buf = try allocator.alloc(f32, ctx_len);
                            @memcpy(h_buf, out_ptrs[ri][src_off .. src_off + ctx_len]);
                            if (full_tmp.len > 0) {
                                const dst_off = (li * n_q + h_glob) * ctx_len;
                                @memcpy(full_tmp[dst_off .. dst_off + ctx_len], h_buf);
                            }
                            const w = flat_weights[li * n_q + h_glob];
                            if (w != 0.0) {
                                for (0..ctx_len) |ti| token_scores[ti] += h_buf[ti] * w;
                            }
                            head_scores[h_done] = .{
                                .layer = @intCast(li),
                                .head = @intCast(h_glob),
                                .token_scores = h_buf,
                            };
                            h_done += 1;
                        }
                    }
                }
                var line_scores: []f32 = &.{};
                if (use_sidecar and req.num_lines > 0) {
                    const sh = &self.spotlight_head.?;
                    const scored = try sh.scoreTokensAndLines(
                        allocator,
                        full_tmp,
                        ctx_len,
                        req.num_lines,
                        req.line_entries,
                        req.line_weights,
                    );
                    if (sidecar_mlp) {
                        allocator.free(token_scores);
                        token_scores = scored.token_scores;
                    } else {
                        allocator.free(scored.token_scores);
                    }
                    line_scores = scored.line_scores;
                }
                q_scores[qi] = .{ .token_scores = token_scores, .line_scores = line_scores, .head_scores = head_scores };
            } else {
                const token_scores = try allocator.alloc(f32, ctx_len);
                errdefer allocator.free(token_scores);
                @memcpy(token_scores, out_ptrs[0][0..ctx_len]);
                for (1..n_ranks) |ri| {
                    for (0..ctx_len) |ti| {
                        token_scores[ti] += out_ptrs[ri][ti];
                    }
                }
                var line_scores: []f32 = &.{};
                if (use_sidecar and req.num_lines > 0) {
                    const sh = &self.spotlight_head.?;
                    line_scores = try sh.calibrateWeightedLines(
                        allocator,
                        token_scores,
                        req.num_lines,
                        req.line_entries,
                        req.line_weights,
                    );
                }
                q_scores[qi] = .{ .token_scores = token_scores, .line_scores = line_scores };
            }
            q_done += 1;
        }

        return .{ .query_scores = q_scores };
    }
};

test "deepseek41 finishSlot emits zero-token completion when tok is null" {
    const allocator = std.testing.allocator;
    var eng: DeepSeek41Engine = undefined;
    eng.allocator = allocator;
    eng.tick = 1;
    eng.total_requests_completed = 0;
    eng.spec_prior = .{};
    eng.deltas = .empty;
    defer eng.deltas.deinit(allocator);

    var sl = Slot{
        .slot_idx = 0,
        .kv = undefined,
        .in_use = true,
        .req_id = 7,
        .orig_prompt_len = 5,
        .generated_count = 0,
        .cached_prompt_tokens = 2,
    };
    try eng.finishSlot(&sl, null, "length");
    try std.testing.expect(!sl.in_use);
    try std.testing.expectEqual(@as(usize, 1), eng.deltas.items.len);
    try std.testing.expect(!eng.deltas.items[0].emit_text);
    try std.testing.expect(eng.deltas.items[0].finished);
    try std.testing.expectEqual(@as(u32, 0), eng.deltas.items[0].token_id);
    try std.testing.expectEqual(@as(usize, 0), eng.deltas.items[0].completion_tokens);
    try std.testing.expectEqualStrings("length", eng.deltas.items[0].finish_reason);
}

test "deepseek41 zero-temperature requests with top_p/top_k select greedy verification path" {
    try std.testing.expect(util.sampling.isGreedy(.{ .temperature = 0.0, .top_p = 0.9, .top_k = 40 }));
    try std.testing.expect(util.sampling.isGreedy(.{ .temperature = -0.1, .top_p = 0.5, .top_k = 0 }));
    try std.testing.expect(util.sampling.isGreedy(.{ .temperature = 0.7, .top_p = 0.9, .top_k = 1 }));
    try std.testing.expect(!util.sampling.isGreedy(.{ .temperature = 0.7, .top_p = 0.9, .top_k = 40 }));
}

test "deepseek41 stopTrimAcceptedCount trims post-EOS verified drafts to emitted prefix" {
    var eng: DeepSeek41Engine = undefined;
    eng.cfg = .{ .max_seq_len = 128 };
    eng.eos = .{};
    eng.eos.set(&.{1});
    const sl = Slot{
        .slot_idx = 0,
        .kv = undefined,
        .eos_token_id = 1,
        .sampling = .{ .max_tokens = 32 },
        .generated_count = 3,
    };
    const r0 = eng.stopTrimAcceptedCount(&sl, 10, &.{ 1, 42, 99 });
    try std.testing.expectEqual(@as(usize, 0), r0.keep_acc);
    try std.testing.expect(r0.stopped_in_drafts);

    const r1 = eng.stopTrimAcceptedCount(&sl, 10, &.{ 77, 1, 99 });
    try std.testing.expectEqual(@as(usize, 1), r1.keep_acc);
    try std.testing.expect(r1.stopped_in_drafts);

    const r_none = eng.stopTrimAcceptedCount(&sl, 10, &.{ 77, 88, 99 });
    try std.testing.expectEqual(@as(usize, 3), r_none.keep_acc);
    try std.testing.expect(!r_none.stopped_in_drafts);
}

test "deepseek41 effectiveVerifyTopP aligns non-positive top_p with sampler" {
    try std.testing.expectEqual(@as(f64, 1.0), DeepSeek41Engine.effectiveVerifyTopP(0.0));
    try std.testing.expectEqual(@as(f64, 1.0), DeepSeek41Engine.effectiveVerifyTopP(-0.25));
    try std.testing.expectEqual(@as(f64, 1.0), DeepSeek41Engine.effectiveVerifyTopP(1.5));
    try std.testing.expectApproxEqAbs(@as(f64, 0.85), DeepSeek41Engine.effectiveVerifyTopP(0.85), 1e-6);
}

test "deepseek41 rebindMtpTpGroup points EP MTP runtime at stored runner tp_group" {
    var rn_src: ds41_runner.Runner = undefined;
    rn_src.tp_group = @as(@typeInfo(@TypeOf(rn_src.tp_group)).optional.child, undefined);
    var rn_dst: ds41_runner.Runner = undefined;
    rn_dst.tp_group = @as(@typeInfo(@TypeOf(rn_dst.tp_group)).optional.child, undefined);

    var mw_ep: mtp_mod.MtpWeights = undefined;
    mw_ep.ep_world = 8;
    var mr_ep: mtp_mod.MtpRuntime = undefined;
    mr_ep.mw = &mw_ep;
    mr_ep.tp_group = &rn_src.tp_group.?;
    var mtp_opt: ?mtp_mod.MtpRuntime = mr_ep;
    DeepSeek41Engine.rebindMtpTpGroup(&mtp_opt, &rn_dst);
    try std.testing.expectEqual(&rn_dst.tp_group.?, mtp_opt.?.tp_group.?);

    var mw_single: mtp_mod.MtpWeights = undefined;
    mw_single.ep_world = 1;
    var mr_single: mtp_mod.MtpRuntime = undefined;
    mr_single.mw = &mw_single;
    mr_single.tp_group = null;
    var mtp_single_opt: ?mtp_mod.MtpRuntime = mr_single;
    DeepSeek41Engine.rebindMtpTpGroup(&mtp_single_opt, &rn_dst);
    try std.testing.expect(mtp_single_opt.?.tp_group == null);
}

test "deepseek41 slotWillMtpVerify enables continuous batching when active_dec >= 4" {
    var eng: DeepSeek41Engine = undefined;
    var mr_dummy: mtp_mod.MtpRuntime = undefined;
    var mw_dummy: mtp_mod.MtpWeights = undefined;
    mw_dummy.block_size = 5;
    mr_dummy.mw = &mw_dummy;
    eng.mtp_rt = mr_dummy;
    eng.cfg = .{ .max_seq_len = 4096, .mtp_steps = .auto };

    var mk_dummy: mtp_mod.MtpKvState = undefined;
    mk_dummy.has_seeded = true;
    mk_dummy.window_cap = 128;
    var sl = Slot{
        .slot_idx = 0,
        .kv = undefined,
        .mtp_kv = mk_dummy,
        .in_use = true,
        .orig_prompt_len = 4,
        .processed_pos = 10,
        .generated_count = 6,
        .sampling = .{ .max_tokens = 32 },
    };
    try std.testing.expect(eng.slotWillMtpVerify(&sl, 1));
    // Prefix hit resetting MTP KV at pos=1000 must gate MTP verification until 128 fresh tokens are seeded.
    sl.mtp_window_valid_from = 1000;
    sl.processed_pos = 1050;
    try std.testing.expect(!eng.slotWillMtpVerify(&sl, 1));
    sl.processed_pos = 1127;
    try std.testing.expect(!eng.slotWillMtpVerify(&sl, 1));
    sl.processed_pos = 1128;
    try std.testing.expect(eng.slotWillMtpVerify(&sl, 1));
    sl.mtp_window_valid_from = 0;
    sl.processed_pos = 10;
    try std.testing.expect(!eng.slotWillMtpVerify(&sl, 4));
    sl.spec_sched.ema_accept = 0.2;
    sl.spec_sched.cooldown_steps = 0;
    try std.testing.expect(!eng.slotWillMtpVerify(&sl, 1));
    sl.spec_sched.ema_accept = 0.72;
    eng.mtp_rt = null;
    try std.testing.expect(!eng.slotWillMtpVerify(&sl, 1));
}

test "deepseek41 nextBatchCursor preserves skipped ready MTP slot before wrapping" {
    // Slots 0 and 2 batched while ready slot 1 (MTP verify) was skipped: next turn visits slot 1.
    try std.testing.expectEqual(@as(usize, 1), DeepSeek41Engine.nextBatchCursor(3, 1, 2));
    // No skipped ready slots: advance past the last batched slot.
    try std.testing.expectEqual(@as(usize, 0), DeepSeek41Engine.nextBatchCursor(3, null, 2));
}

test "deepseek41 spotlightScore vtable, head shape validation, and per-head sidecar gate" {
    const a = std.testing.allocator;
    _ = &DeepSeek41Engine.spotlightScore;
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(abi.Hix2Ds41SpotlightMlaArgs));

    // Sidecar MLP needs per-head capture only when num_lines > 0 and ctx_len <= max_seq_len.
    try std.testing.expect(DeepSeek41Engine.spotlightSidecarNeedsPerHead(true, 32, 4, 2048, 262_144));
    try std.testing.expect(!DeepSeek41Engine.spotlightSidecarNeedsPerHead(true, 0, 4, 2048, 262_144));
    try std.testing.expect(!DeepSeek41Engine.spotlightSidecarNeedsPerHead(false, 32, 4, 2048, 262_144));
    try std.testing.expect(!DeepSeek41Engine.spotlightSidecarNeedsPerHead(true, 32, 0, 2048, 262_144));
    try std.testing.expect(!DeepSeek41Engine.spotlightSidecarNeedsPerHead(true, 32, 4, 300_000, 262_144));

    const bad_hw: [6 * 16]f32 = @splat(1.0);
    const bad_st = try spotlight_head_mod.appendTestSafetensors(a, &.{
        .{ .name = "head_weights", .shape = &.{ 6, 16 }, .vals = &bad_hw },
    });
    defer a.free(bad_st);
    var bad_sh = try spotlight_head_mod.SpotlightHead.loadFromSliceForShape(a, bad_st, 6, 16);
    defer bad_sh.deinit();
    try std.testing.expectError(error.InvalidSpotlightHeadShape, validateSpotlightHeadShape(&bad_sh, 50, 64));

    const ok_hw: [4 * 8]f32 = @splat(1.0 / (4.0 * 8.0));
    const ok_st = try spotlight_head_mod.appendTestSafetensors(a, &.{
        .{ .name = "head_weights", .shape = &.{ 4, 8 }, .vals = &ok_hw },
    });
    defer a.free(ok_st);
    var ok_sh = try spotlight_head_mod.SpotlightHead.loadFromSliceForShape(a, ok_st, 4, 8);
    defer ok_sh.deinit();
    try validateSpotlightHeadShape(&ok_sh, 4, 8);
}

test "deepseek41 PrefixKvSnapshot captures once and restores exact prefix KV across query suffixes" {
    const a = std.testing.allocator;
    const Mock = struct {
        alloc: std.mem.Allocator,
        allocs: usize = 0,
        frees: usize = 0,
        copies: usize = 0,
        copy_bytes: usize = 0,

        fn get(ctx: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ctx));
        }
        fn allocMem(ctx: *anyopaque, dev: u32, size: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self = get(ctx);
            const buf = self.alloc.alloc(u8, size) catch return error.OutOfMemory;
            @memset(buf, 0);
            self.allocs += 1;
            return .{
                .va = @intFromPtr(buf.ptr),
                .size = size,
                .dev_idx = dev,
                .kind = kind,
                .handle = 0,
                .host_ptr = buf.ptr,
            };
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const self = get(ctx);
            if (buf.host_ptr) |p| {
                self.alloc.free(p[0..buf.size]);
                self.frees += 1;
            }
        }
        fn submitCopyAsync(ctx: *anyopaque, _: hal.QueueHandle, dst_va: u64, src_va: u64, nbytes: usize, _: ?*hal.Signal) hal.Error!void {
            const self = get(ctx);
            const dst: [*]u8 = @ptrFromInt(dst_va);
            const src: [*]const u8 = @ptrFromInt(src_va);
            @memcpy(dst[0..nbytes], src[0..nbytes]);
            self.copies += 1;
            self.copy_bytes += nbytes;
        }
    };
    var mock: Mock = .{ .alloc = a };
    var vt: hal.DeviceHAL.VTable = undefined;
    vt.allocMem = Mock.allocMem;
    vt.freeMem = Mock.freeMem;
    vt.submitCopyAsync = Mock.submitCopyAsync;
    const dev: hal.DeviceHAL = .{ .ctx = &mock, .vtable = &vt };

    const n_layers: u32 = 2;
    const win_cap: u32 = 4;
    const hd: u32 = 8;
    const win_bytes: usize = @as(usize, n_layers) * win_cap * hd * 2;
    const part_bytes: usize = @as(usize, 2) * hd * 2;

    const win_r0 = try a.alloc(u8, win_bytes);
    defer a.free(win_r0);
    const win_r1 = try a.alloc(u8, win_bytes);
    defer a.free(win_r1);
    const pkv_r0 = try a.alloc(u8, part_bytes);
    defer a.free(pkv_r0);
    const pg_r0 = try a.alloc(u8, part_bytes);
    defer a.free(pg_r0);
    const pkv_r1 = try a.alloc(u8, part_bytes);
    defer a.free(pkv_r1);
    const pg_r1 = try a.alloc(u8, part_bytes);
    defer a.free(pg_r1);

    // Distinct post-prefix state per rank and buffer.
    for (win_r0, 0..) |*b, i| b.* = @truncate(i +% 1);
    for (win_r1, 0..) |*b, i| b.* = @truncate(i +% 71);
    for (pkv_r0, 0..) |*b, i| b.* = @truncate(i +% 13);
    for (pg_r0, 0..) |*b, i| b.* = @truncate(i +% 29);
    for (pkv_r1, 0..) |*b, i| b.* = @truncate(i +% 47);
    for (pg_r1, 0..) |*b, i| b.* = @truncate(i +% 83);

    const exp_win_r0 = try a.dupe(u8, win_r0);
    defer a.free(exp_win_r0);
    const exp_win_r1 = try a.dupe(u8, win_r1);
    defer a.free(exp_win_r1);
    const exp_pkv_r0 = try a.dupe(u8, pkv_r0);
    defer a.free(exp_pkv_r0);
    const exp_pg_r0 = try a.dupe(u8, pg_r0);
    defer a.free(exp_pg_r0);
    const exp_pkv_r1 = try a.dupe(u8, pkv_r1);
    defer a.free(exp_pkv_r1);
    const exp_pg_r1 = try a.dupe(u8, pg_r1);
    defer a.free(exp_pg_r1);

    var ranks: [2]ds41_runner.RankState = undefined;
    ranks[0].dev_idx = 0;
    ranks[0].q = .{ .dev_idx = 0, .idx = 1 };
    ranks[1].dev_idx = 1;
    ranks[1].q = .{ .dev_idx = 1, .idx = 2 };

    var kv: ds41_runner.KvState = undefined;
    kv.n_ranks = 2;
    kv.n_layers = n_layers;
    kv.window_cap = win_cap;
    kv.kv_stride_elems = hd;
    kv.n_owners = 2; // owner 0 ratio=1 (skipped), owner 1 ratio=2 (captured)
    kv.ranks[0].owner_ratios = @splat(1);
    kv.ranks[0].owner_ratios[1] = 2;
    kv.ranks[0].window_va = @intFromPtr(win_r0.ptr);
    kv.ranks[0].partial_kv_vas = @splat(0);
    kv.ranks[0].partial_gate_vas = @splat(0);
    kv.ranks[0].partial_kv_vas[1] = @intFromPtr(pkv_r0.ptr);
    kv.ranks[0].partial_gate_vas[1] = @intFromPtr(pg_r0.ptr);

    kv.ranks[1].owner_ratios = kv.ranks[0].owner_ratios;
    kv.ranks[1].window_va = @intFromPtr(win_r1.ptr);
    kv.ranks[1].partial_kv_vas = @splat(0);
    kv.ranks[1].partial_gate_vas = @splat(0);
    kv.ranks[1].partial_kv_vas[1] = @intFromPtr(pkv_r1.ptr);
    kv.ranks[1].partial_gate_vas[1] = @intFromPtr(pg_r1.ptr);

    var snap: DeepSeek41Engine.PrefixKvSnapshot = .{};
    defer snap.deinit(dev);
    try snap.capture(dev, &ranks, &kv);
    try std.testing.expectEqual(@as(usize, 1), snap.n_partial_owners);
    try std.testing.expectEqual(@as(u8, 1), snap.partial_owners[0]);
    try std.testing.expectEqual(@as(usize, 4), mock.allocs); // 2 ranks * (win + packed partial)
    try std.testing.expectEqual(@as(usize, 6), mock.copies); // 2 ranks * (win + pkv + pg)

    // Simulate 3 query suffixes overwriting window + partial buffers, then restoring before each next suffix.
    for (0..3) |qi| {
        const fill: u8 = @truncate(0xA0 + qi);
        @memset(win_r0, fill);
        @memset(win_r1, fill ^ 0x55);
        @memset(pkv_r0, fill +% 1);
        @memset(pg_r0, fill +% 2);
        @memset(pkv_r1, fill +% 3);
        @memset(pg_r1, fill +% 4);

        try snap.restore(dev, &ranks, &kv);
        try std.testing.expectEqualSlices(u8, exp_win_r0, win_r0);
        try std.testing.expectEqualSlices(u8, exp_win_r1, win_r1);
        try std.testing.expectEqualSlices(u8, exp_pkv_r0, pkv_r0);
        try std.testing.expectEqualSlices(u8, exp_pg_r0, pg_r0);
        try std.testing.expectEqualSlices(u8, exp_pkv_r1, pkv_r1);
        try std.testing.expectEqualSlices(u8, exp_pg_r1, pg_r1);
    }

    snap.deinit(dev);
    try std.testing.expectEqual(mock.allocs, mock.frees);
}

test "deepseek41 effectiveSteerCacheSalt isolates steered, unsteered, and different-alpha prefix reuse" {
    const alloc = std.testing.allocator;
    var active_layers = [_]bool{ false, true };
    var dirs = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.6, 0.8, 0.0, 0.0 };
    var scales = [_]f32{ 1.0, 1.0 };
    var plan = @import("../../loader/glp.zig").SteeringPlan{
        .allocator = alloc,
        .spec_version = 4,
        .mode = .project,
        .hook_point = .hc_fold_pre_engram,
        .clamp = .none,
        .stream_conv = .mean,
        .derived_at = null,
        .content_sha256 = null,
        .probe_sha256 = null,
        .computed_payload_sha256 = @splat(0),
        .static_salt_digest = @splat(0x77),
        .alpha_default = 1.0,
        .clamp_tau_default = 0.0,
        .rank = 1,
        .orthonormal = true,
        .has_probes = false,
        .has_biases = false,
        .has_taus = false,
        .num_layers = 2,
        .hidden_size = 4,
        .model_hidden_size = 4,
        .hc_count = 4,
        .dirs_f32 = &dirs,
        .probes_f32 = &.{},
        .dir_layer_scales = &scales,
        .dir_layer_biases = &.{},
        .dir_layer_taus = &.{},
        .layer_active = &active_layers,
        .layer_mask_words = .{ 0b10, 0 },
        .warnings = &.{},
    };
    const MockHal = struct {
        va: u64 = 0x5000_0000,
        alloc: std.mem.Allocator,
        fn allocMem(ctx: *anyopaque, dev_idx: u32, size: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const buf = self.alloc.alloc(u8, size) catch return error.OutOfMemory;
            @memset(buf, 0);
            const v = self.va;
            self.va += std.mem.alignForward(u64, @max(size, 4096), 4096);
            return .{
                .va = v,
                .size = size,
                .handle = @intFromPtr(buf.ptr),
                .host_ptr = buf.ptr,
                .kind = kind,
                .dev_idx = dev_idx,
            };
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const ptr: [*]u8 = @ptrFromInt(buf.handle);
            self.alloc.free(ptr[0..@intCast(buf.size)]);
        }
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
    };
    var mock = MockHal{ .alloc = alloc };
    var vt: hal.DeviceHAL.VTable = undefined;
    vt.allocMem = MockHal.allocMem;
    vt.freeMem = MockHal.freeMem;
    vt.copyH2D = MockHal.copyH2D;
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &vt };
    const dummy_k = std.mem.zeroes(glp_runtime.GlpKernels);
    var eng: DeepSeek41Engine = undefined;
    eng.rn.steer = null;
    eng.rn.act_prog = null;
    try std.testing.expectEqual(@as(u128, 0), eng.effectiveSteerCacheSalt(null));
    try std.testing.expectEqual(@as(u128, 0), eng.effectiveSteerCacheSalt(1.0));

    const rt_rank = try glp_runtime.GlpRuntime.initEx(alloc, dev, 0, dummy_k, &plan, 4, .host_pinned);
    var host_a: [4]f32 = @splat(1.0);
    var st = ds41_runner.DeepSeek41SteerRuntime{
        .allocator = alloc,
        .plan = plan,
        .default_alpha = 1.0,
        .host_tok_alphas = &host_a,
        .tp_world = 1,
    };
    st.ranks[0] = rt_rank;
    st.allocated_ranks[0] = true;
    eng.rn.steer = st;
    defer {
        eng.rn.steer.?.ranks[0].deinit();
        eng.rn.steer.?.allocated_ranks[0] = false;
        eng.rn.steer = null;
    }

    const s_zero = eng.effectiveSteerCacheSalt(0.0);
    const s_def = eng.effectiveSteerCacheSalt(null);
    const s_one = eng.effectiveSteerCacheSalt(1.0);
    const s_two = eng.effectiveSteerCacheSalt(2.0);
    try std.testing.expectEqual(@as(u128, 0), s_zero);
    try std.testing.expectEqual(s_def, s_one);
    try std.testing.expect(s_one != 0);
    try std.testing.expect(s_two != 0);
    try std.testing.expect(s_one != s_two);
}

test "deepseek41 computeAdaptivePrefillChunk and alignChunkToCheckpoint prevent decode stalls" {
    // No ready decode: always preserve full max_chunk for peak cold-prefill throughput.
    try std.testing.expectEqual(@as(usize, 2048), DeepSeek41Engine.computeAdaptivePrefillChunk(8192, 2048, false, 1.5, 150.0));
    try std.testing.expectEqual(@as(usize, 300), DeepSeek41Engine.computeAdaptivePrefillChunk(300, 2048, false, 1.5, 150.0));
    try std.testing.expectEqual(@as(usize, 0), DeepSeek41Engine.computeAdaptivePrefillChunk(0, 2048, true, 1.5, 150.0));

    // Ready decode with uninitialized EMA: conservative 256-token start.
    try std.testing.expectEqual(@as(usize, 256), DeepSeek41Engine.computeAdaptivePrefillChunk(8192, 2048, true, 0.0, 150.0));
    // Slow prefill (2.0 ms/tok -> 75 tok target): floor at 128 tokens (or 256 when FITQ2 dual-stage requires >= 256).
    try std.testing.expectEqual(@as(usize, 128), DeepSeek41Engine.computeAdaptivePrefillChunk(8192, 2048, true, 2.0, 150.0));
    try std.testing.expectEqual(@as(usize, 256), DeepSeek41Engine.computeAdaptivePrefillChunkEx(8192, 2048, true, 4.0, 150.0, 256));
    // Medium prefill (0.45 ms/tok -> 333 -> 64-aligned 320).
    try std.testing.expectEqual(@as(usize, 320), DeepSeek41Engine.computeAdaptivePrefillChunk(8192, 2048, true, 0.45, 150.0));
    // Fast prefill (0.1 ms/tok -> 1500): capped at MIXED_PREFILL_MAX_CHUNK (512).
    try std.testing.expectEqual(@as(usize, 512), DeepSeek41Engine.computeAdaptivePrefillChunk(8192, 2048, true, 0.1, 150.0));
    // Small remaining tail clamps cleanly.
    try std.testing.expectEqual(@as(usize, 77), DeepSeek41Engine.computeAdaptivePrefillChunk(77, 2048, true, 0.1, 150.0));

    // EMA ignores tiny chunks (< 32) and blends normally otherwise.
    try std.testing.expectEqual(@as(f64, 0.0), DeepSeek41Engine.updatePrefillMsPerTokEma(0.0, 10_000_000, 16));
    const ema1 = DeepSeek41Engine.updatePrefillMsPerTokEma(0.0, 200_000_000, 200);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), ema1, 1e-6);
    const ema2 = DeepSeek41Engine.updatePrefillMsPerTokEma(ema1, 400_000_000, 200);
    try std.testing.expectApproxEqAbs(@as(f64, 1.3), ema2, 1e-6);

    // Checkpoint alignment leaves 2048-aligned prefill untouched and snaps crossing mixed chunks.
    try std.testing.expectEqual(@as(usize, 2048), DeepSeek41Engine.alignChunkToCheckpoint(0, 2048, 4096));
    try std.testing.expectEqual(@as(usize, 2048), DeepSeek41Engine.alignChunkToCheckpoint(2048, 2048, 4096));
    try std.testing.expectEqual(@as(usize, 196), DeepSeek41Engine.alignChunkToCheckpoint(3900, 512, 4096));
    try std.testing.expectEqual(@as(usize, 6), DeepSeek41Engine.alignChunkToCheckpoint(4090, 128, 4096));
    try std.testing.expectEqual(@as(usize, 128), DeepSeek41Engine.alignChunkToCheckpoint(4100, 128, 4096));
    try std.testing.expectEqual(@as(usize, 2048), DeepSeek41Engine.effectiveCkptInterval(65_536, 4096));
    try std.testing.expectEqual(@as(usize, 2048), DeepSeek41Engine.effectiveCkptInterval(131_072, 4096));
    try std.testing.expectEqual(@as(usize, 4096), DeepSeek41Engine.effectiveCkptInterval(200_000, 4096));
    try std.testing.expectEqual(@as(usize, 0), DeepSeek41Engine.effectiveCkptInterval(65_536, 0));
    try std.testing.expectEqual(@as(usize, 2048), DeepSeek41Engine.effectiveCkptIntervalForMode(65_536, 4096, 4096, false));
    try std.testing.expectEqual(@as(usize, 4096), DeepSeek41Engine.effectiveCkptIntervalForMode(65_536, 4096, 4096, true));
    try std.testing.expectEqual(@as(usize, 4096), DeepSeek41Engine.effectiveCkptIntervalForMode(65_536, 2048, 4096, true));
    try std.testing.expectEqual(@as(usize, 0), DeepSeek41Engine.effectiveCkptIntervalForMode(65_536, 0, 4096, true));
    try std.testing.expectEqual(@as(usize, 4096), DeepSeek41Engine.alignChunkToCheckpointForMode(0, 4096, 4096, 4096, true));
    try std.testing.expectEqual(@as(usize, 4096), DeepSeek41Engine.alignChunkToCheckpointForMode(512, 4096, 4096, 4096, true));
    try std.testing.expectEqual(@as(usize, 3584), DeepSeek41Engine.alignChunkToCheckpointForMode(512, 4096, 4096, 4096, false));
    try std.testing.expect(DeepSeek41Engine.crossedCheckpointBoundary(512, 4608, 4096));
    try std.testing.expect(DeepSeek41Engine.crossedCheckpointBoundary(4608, 8704, 4096));
    try std.testing.expect(DeepSeek41Engine.crossedCheckpointBoundary(0, 4096, 4096));
    try std.testing.expect(!DeepSeek41Engine.crossedCheckpointBoundary(512, 1024, 4096));
    try std.testing.expect(!DeepSeek41Engine.crossedCheckpointBoundary(512, 4608, 0));
}

test "deepseek41 HostPrefixCache supports exact reuse, divergent-suffix checkpoint reuse, salt isolation, key affinity, and LRU eviction" {
    const a = std.testing.allocator;
    const Mock = struct {
        fn copyH2D(_: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
            const dst = buf.host_ptr.?[offset .. offset + src.len];
            @memcpy(dst, src);
        }
        fn copyD2H(_: *anyopaque, dst: []u8, buf: hal.GpuBuf, offset: usize) hal.Error!void {
            const src = buf.host_ptr.?[offset .. offset + dst.len];
            @memcpy(dst, src);
        }
    };
    var vt: hal.DeviceHAL.VTable = undefined;
    vt.copyH2D = Mock.copyH2D;
    vt.copyD2H = Mock.copyD2H;
    var dummy_ctx: u8 = 0;
    const dev: hal.DeviceHAL = .{ .ctx = &dummy_ctx, .vtable = &vt };

    const makeKv = struct {
        fn init(alloc: std.mem.Allocator) !struct { mem0: []u8, mem1: []u8, kv: ds41_runner.KvState } {
            const sz: usize = 4096;
            const mem0 = try alloc.alloc(u8, sz);
            const mem1 = try alloc.alloc(u8, sz);
            @memset(mem0, 0);
            @memset(mem1, 0);
            var kv: ds41_runner.KvState = undefined;
            kv.n_ranks = 2;
            kv.is_metal = false;
            kv.n_owners = 1;
            kv.n_layers = 1;
            kv.kv_stride_elems = 32;
            kv.idx_stride_elems = 8;
            kv.window_cap = 2;
            kv.main_kv_row_bytes = 64;
            kv.main_kv_is_i8 = false;
            kv.owner_ratios = @splat(1);
            kv.owner_ratios[0] = 2;
            for ([_][]u8{ mem0, mem1 }, 0..) |m, ri| {
                const base = @intFromPtr(m.ptr);
                kv.ranks[ri] = .{
                    .arena = .{
                        .buf = .{
                            .va = base,
                            .size = sz,
                            .dev_idx = @intCast(ri),
                            .kind = .host_pinned,
                            .handle = 0,
                            .host_ptr = m.ptr,
                        },
                        .offset = sz,
                    },
                    .window_va = base + 0, // 1 * 2 * 32 * 2 = 128 B
                    .main_kv_vas = @splat(0),
                    .index_k_vas = @splat(0),
                    .partial_kv_vas = @splat(0),
                    .partial_gate_vas = @splat(0),
                    .window_backup_va = 0,
                    .verify_comp_kv_va = 0,
                    .verify_comp_gate_va = 0,
                    .owner_ratios = kv.owner_ratios,
                    .main_kv_is_i8 = false,
                    .main_kv_row_bytes = 64,
                };
                kv.ranks[ri].main_kv_vas[0] = base + 256; // up to 10 rows * 64 = 640 B
                kv.ranks[ri].index_k_vas[0] = base + 1024; // up to 10 rows * 16 = 160 B
                kv.ranks[ri].index_k_i8_vas[0] = base + 1280; // up to 10 rows * 8 = 80 B
                kv.ranks[ri].index_k_sc_vas[0] = base + 1408; // up to 10 rows * 4 = 40 B
                kv.ranks[ri].partial_kv_vas[0] = base + 1536; // 2 * 32 * 2 = 128 B
                kv.ranks[ri].partial_gate_vas[0] = base + 1792; // 128 B
            }
            return .{ .mem0 = mem0, .mem1 = mem1, .kv = kv };
        }
    }.init;

    var src_kv = try makeKv(a);
    defer a.free(src_kv.mem0);
    defer a.free(src_kv.mem1);
    var dst_kv = try makeKv(a);
    defer a.free(dst_kv.mem0);
    defer a.free(dst_kv.mem1);

    // Stamp distinct checkpoint bytes at pos=4 (2 rows) and final bytes at pos=8 (4 rows).
    for (0..src_kv.mem0.len) |i| {
        src_kv.mem0[i] = @truncate(i +% 11);
        src_kv.mem1[i] = @truncate(i +% 53);
    }
    var pending: std.ArrayList(WindowCheckpoint) = .empty;
    defer {
        for (pending.items) |*ck| ck.deinit(a);
        pending.deinit(a);
    }
    const ck4 = try WindowCheckpoint.capture(a, dev, &src_kv.kv, 4);
    try pending.append(a, ck4);

    // Mutate window + partial after checkpoint to confirm checkpoint restore recovers pos=4 state.
    @memset(src_kv.mem0[0..128], 0xEE);
    @memset(src_kv.mem1[0..128], 0xDD);

    const p_full = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    const ng_full = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var cache: HostPrefixCache = .{ .max_bytes = 64 * 1024, .min_tokens = 4, .ckpt_interval = 4 };
    defer cache.deinit(a);

    const est_snap = HostPrefixSnapshot.estimateBytes(&src_kv.kv, p_full.len, ng_full.len);
    const snap = try HostPrefixSnapshot.captureFromSlot(a, dev, &src_kv.kv, &p_full, &ng_full, 0x1234, 0xABCD, 10, &pending);
    try std.testing.expectEqual(est_snap, snap.total_bytes - snap.ckpts.items[0].total_bytes);
    try cache.insert(a, snap, null);
    try std.testing.expectEqual(@as(usize, 1), cache.entries.items.len);

    // Salt isolation: different steer salt must miss.
    try std.testing.expect(cache.findBestMatch(&[_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 99 }, 0x9999, 0xABCD) == null);

    // Exact match continuation: restores all 8 tokens + final window.
    const p_ext = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 42 };
    const m_ext = cache.findBestMatch(&p_ext, 0x1234, 0xABCD).?;
    try std.testing.expectEqual(@as(usize, 8), m_ext.hit_len);
    try std.testing.expect(m_ext.ckpt_idx == null);
    try std.testing.expect(m_ext.key_match);

    // Divergent suffix after pos=4: matches checkpoint at pos=4 and restores pre-mutation window.
    const p_div = [_]u32{ 10, 11, 12, 13, 14, 99, 98, 97 };
    const m_div = cache.findBestMatch(&p_div, 0x1234, null).?;
    try std.testing.expectEqual(@as(usize, 4), m_div.hit_len);
    try std.testing.expect(m_div.ckpt_idx != null);

    var ng_dst = engram_mod.NgramHashState.init(a);
    defer ng_dst.deinit();
    const restored_pos = try cache.entries.items[m_div.entry_idx].restoreIntoSlot(a, dev, &dst_kv.kv, &ng_dst, m_div.ckpt_idx);
    try std.testing.expectEqual(@as(usize, 4), restored_pos);
    try std.testing.expectEqualSlices(i32, ng_full[0..4], ng_dst.history.items);
    // Window at checkpoint pos=4 must NOT contain the pos=8 mutation (0xEE / 0xDD).
    try std.testing.expectEqual(@as(u8, 11), dst_kv.mem0[0]);
    try std.testing.expectEqual(@as(u8, 53), dst_kv.mem1[0]);
    // Main KV (2 rows * 64 = 128 B) and index_k_i8 (2 rows * 8 = 16 B) match bit-exact.
    try std.testing.expectEqualSlices(u8, src_kv.mem0[256 .. 256 + 128], dst_kv.mem0[256 .. 256 + 128]);
    try std.testing.expectEqualSlices(u8, src_kv.mem1[1280 .. 1280 + 16], dst_kv.mem1[1280 .. 1280 + 16]);
    try std.testing.expectEqualSlices(u8, src_kv.mem1[1408 .. 1408 + 8], dst_kv.mem1[1408 .. 1408 + 8]);

    // LRU eviction respects pinned_idx even when pinned entry is older and vi < pinned_idx.
    const p_other = [_]u32{ 20, 21, 22, 23, 24, 25, 26, 27 };
    const snap2 = try HostPrefixSnapshot.captureFromSlot(a, dev, &src_kv.kv, &p_other, &ng_full, 0x1234, null, 20, &pending);
    const two_fit = cache.entries.items[0].total_bytes + snap2.total_bytes;
    cache.max_bytes = two_fit;
    var pin0: usize = 0;
    try cache.insert(a, snap2, &pin0);
    try std.testing.expectEqual(@as(usize, 2), cache.entries.items.len);

    const p_third = [_]u32{ 30, 31, 32, 33, 34, 35, 36, 37 };
    const snap3 = try HostPrefixSnapshot.captureFromSlot(a, dev, &src_kv.kv, &p_third, &ng_full, 0x1234, null, 30, &pending);
    // Pin index 1 (snap2); oldest unpinned index 0 must be evicted and pin1 decremented to 0 in place.
    var pin1: usize = 1;
    try cache.insert(a, snap3, &pin1);
    try std.testing.expectEqual(@as(usize, 0), pin1);
    try std.testing.expectEqual(@as(usize, 2), cache.entries.items.len);
    try std.testing.expectEqualSlices(u32, &p_other, cache.entries.items[pin1].tokens);
    try std.testing.expect(cache.hasExact(&p_other, 0x1234));
    try std.testing.expect(cache.hasExact(&p_third, 0x1234));
}

test "deepseek41 autoHostPrefixCacheBudgetBytes reserves safety headroom and caps at 16 GiB" {
    try std.testing.expectEqual(@as(usize, 0), autoHostPrefixCacheBudgetBytes(null));
    try std.testing.expectEqual(@as(usize, 0), autoHostPrefixCacheBudgetBytes(16 * 1024 * 1024 * 1024));
    try std.testing.expectEqual(@as(usize, 0), autoHostPrefixCacheBudgetBytes(32 * 1024 * 1024 * 1024));
    // 64 GiB avail -> (64 - 32) / 4 = 8 GiB
    try std.testing.expectEqual(@as(usize, 8 * 1024 * 1024 * 1024), autoHostPrefixCacheBudgetBytes(64 * 1024 * 1024 * 1024));
    // 400 GiB avail -> capped at 16 GiB
    try std.testing.expectEqual(@as(usize, 16 * 1024 * 1024 * 1024), autoHostPrefixCacheBudgetBytes(400 * 1024 * 1024 * 1024));
    // cgroup v2 / v1 limit parsing clamps auto cache budget cleanly.
    try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), parseCgroupAvailable("max\n", "123\n"));
    try std.testing.expectEqual(@as(?u64, std.math.maxInt(u64)), parseCgroupAvailable("9223372036854771712\n", "123\n"));
    try std.testing.expectEqual(@as(?u64, 40 * 1024 * 1024 * 1024), parseCgroupAvailable("48318382080\n", "5368709120\n"));
    try std.testing.expectEqual(@as(?u64, 0), parseCgroupAvailable("100\n", "250\n"));
    try std.testing.expectEqual(@as(?u64, null), parseCgroupAvailable("bad\n", "0\n"));
    try std.testing.expectEqual(@as(?u64, null), parseCgroupAvailable("1024\n", "bad\n"));
}

test "deepseek41 hasColdMoeExperts distinguishes resident vs cold FITQ2 banks" {
    var layer_res: ds41_weights.LayerWeights = undefined;
    var bank_res: @FieldType(ds41_weights.Ds41ExpertBank, "fitq2") = undefined;
    bank_res.cold_pages_va = 0;
    bank_res.host_experts = 0;
    layer_res.experts = .{ .fitq2 = bank_res };
    var w_res: ds41_weights.DeepSeek41Weights = undefined;
    w_res.has_offloaded_moe = false;
    w_res.layers = @constCast(&[_]ds41_weights.LayerWeights{layer_res});
    try std.testing.expect(!DeepSeek41Engine.hasColdMoeExperts(&w_res));

    var layer_host = layer_res;
    var bank_host = bank_res;
    bank_host.host_experts = 46;
    layer_host.experts = .{ .fitq2 = bank_host };
    var w_host: ds41_weights.DeepSeek41Weights = undefined;
    w_host.has_offloaded_moe = false;
    w_host.layers = @constCast(&[_]ds41_weights.LayerWeights{layer_host});
    try std.testing.expect(DeepSeek41Engine.hasColdMoeExperts(&w_host));

    var layer_cold = layer_res;
    var bank_cold = bank_res;
    bank_cold.cold_pages_va = 0x1000;
    layer_cold.experts = .{ .fitq2 = bank_cold };
    var w_cold: ds41_weights.DeepSeek41Weights = undefined;
    w_cold.has_offloaded_moe = false;
    w_cold.layers = @constCast(&[_]ds41_weights.LayerWeights{layer_cold});
    try std.testing.expect(DeepSeek41Engine.hasColdMoeExperts(&w_cold));
}

test "deepseek41 HostPrefixCache bounds pending checkpoint bytes across concurrent slots" {
    const a = std.testing.allocator;
    var cache: HostPrefixCache = .{ .max_bytes = 250 };
    defer cache.deinit(a);

    var slot_a: std.ArrayList(WindowCheckpoint) = .empty;
    defer {
        for (slot_a.items) |*ck| ck.deinit(a);
        slot_a.deinit(a);
    }
    var slot_b: std.ArrayList(WindowCheckpoint) = .empty;
    defer {
        for (slot_b.items) |*ck| ck.deinit(a);
        slot_b.deinit(a);
    }

    // Slot A reserves two 100-byte pending checkpoints (200 / 250 B used).
    try std.testing.expect(cache.reservePendingCheckpointBytes(a, 100, &slot_a));
    try slot_a.append(a, .{ .pos = 2048, .total_bytes = 100 });
    cache.pending_ckpt_bytes += 100;

    try std.testing.expect(cache.reservePendingCheckpointBytes(a, 100, &slot_a));
    try slot_a.append(a, .{ .pos = 4096, .total_bytes = 100 });
    cache.pending_ckpt_bytes += 100;
    try std.testing.expectEqual(@as(usize, 200), cache.pending_ckpt_bytes);

    // Slot A requesting a 3rd 100-byte checkpoint drops its oldest (pos=2048) to stay <= 250 B.
    try std.testing.expect(cache.reservePendingCheckpointBytes(a, 100, &slot_a));
    try std.testing.expectEqual(@as(usize, 1), slot_a.items.len);
    try std.testing.expectEqual(@as(usize, 4096), slot_a.items[0].pos);
    try std.testing.expectEqual(@as(usize, 100), cache.pending_ckpt_bytes);
    try slot_a.append(a, .{ .pos = 6144, .total_bytes = 100 });
    cache.pending_ckpt_bytes += 100;

    // Slot B (empty pending list) cannot exceed max_bytes while slot A holds 200 B.
    try std.testing.expect(!cache.reservePendingCheckpointBytes(a, 100, &slot_b));
    try std.testing.expectEqual(@as(usize, 200), cache.pending_ckpt_bytes);

    // Single request larger than max_bytes is rejected immediately.
    try std.testing.expect(!cache.reservePendingCheckpointBytes(a, 300, &slot_b));
}

test "deepseek41 WindowCheckpoint.capture and captureFromSlot avoid double-free on copy error" {
    const a = std.testing.allocator;
    const FailMock = struct {
        calls: usize = 0,
        fail_at: usize,
        fn copyD2H(ctx: *anyopaque, dst: []u8, buf: hal.GpuBuf, offset: usize) hal.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            if (self.calls == self.fail_at) return error.Timeout;
            @memcpy(dst, buf.host_ptr.?[offset .. offset + dst.len]);
        }
    };
    const mem = try a.alloc(u8, 4096);
    defer a.free(mem);
    @memset(mem, 7);
    const base = @intFromPtr(mem.ptr);
    var kv: ds41_runner.KvState = undefined;
    kv.n_ranks = 1;
    kv.is_metal = false;
    kv.n_owners = 1;
    kv.n_layers = 1;
    kv.kv_stride_elems = 32;
    kv.idx_stride_elems = 8;
    kv.window_cap = 2;
    kv.main_kv_row_bytes = 64;
    kv.main_kv_is_i8 = false;
    kv.owner_ratios = @splat(1);
    kv.owner_ratios[0] = 2;
    kv.ranks[0] = .{
        .arena = .{
            .buf = .{
                .va = base,
                .size = mem.len,
                .dev_idx = 0,
                .kind = .host_pinned,
                .handle = 0,
                .host_ptr = mem.ptr,
            },
            .offset = mem.len,
        },
        .window_va = base,
        .main_kv_vas = @splat(0),
        .index_k_vas = @splat(0),
        .partial_kv_vas = @splat(0),
        .partial_gate_vas = @splat(0),
        .window_backup_va = 0,
        .verify_comp_kv_va = 0,
        .verify_comp_gate_va = 0,
        .owner_ratios = kv.owner_ratios,
        .main_kv_is_i8 = false,
        .main_kv_row_bytes = 64,
    };
    kv.ranks[0].main_kv_vas[0] = base + 256;
    kv.ranks[0].partial_kv_vas[0] = base + 1024;
    kv.ranks[0].partial_gate_vas[0] = base + 1280;

    // Fail on the 3rd copyD2H (gate buffer after window + partial_kv already stored).
    var fm = FailMock{ .fail_at = 3 };
    var vt: hal.DeviceHAL.VTable = undefined;
    vt.copyD2H = FailMock.copyD2H;
    const dev: hal.DeviceHAL = .{ .ctx = &fm, .vtable = &vt };
    try std.testing.expectError(error.Timeout, WindowCheckpoint.capture(a, dev, &kv, 4));

    // Confirm captureFromSlot leaves pending_ckpts intact when an earlier copyD2H fails.
    var ok_mock = FailMock{ .fail_at = 999 };
    const ok_dev: hal.DeviceHAL = .{ .ctx = &ok_mock, .vtable = &vt };
    var pending: std.ArrayList(WindowCheckpoint) = .empty;
    defer {
        for (pending.items) |*ck| ck.deinit(a);
        pending.deinit(a);
    }
    try pending.append(a, try WindowCheckpoint.capture(a, ok_dev, &kv, 4));
    fm = .{ .fail_at = 4 };
    try std.testing.expectError(error.Timeout, HostPrefixSnapshot.captureFromSlot(a, dev, &kv, &.{ 1, 2, 3, 4, 5, 6 }, &.{}, 0, null, 1, &pending));
    try std.testing.expectEqual(@as(usize, 1), pending.items.len);
}

test "deepseek41 HostPrefixCache.insert frees snapshot and preserves used_bytes on append OOM" {
    const a = std.testing.allocator;
    const snap: HostPrefixSnapshot = .{
        .tokens = try a.dupe(u32, &.{ 1, 2, 3, 4 }),
        .ngram_history = try a.dupe(i32, &.{ 5, 6 }),
        .steer_cache_salt = 0,
        .prompt_cache_key_hash = null,
        .pos = 4,
        .last_used = 1,
        .total_bytes = 24,
    };

    var cache: HostPrefixCache = .{ .max_bytes = 4096, .min_tokens = 1 };
    defer cache.deinit(a);

    var fail_state = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    try std.testing.expectError(error.OutOfMemory, cache.insert(fail_state.allocator(), snap, null));
    try std.testing.expectEqual(@as(usize, 0), cache.entries.items.len);
    try std.testing.expectEqual(@as(usize, 0), cache.used_bytes);
}

test "deepseek41 capFitq2AutoDraftK allows adaptive k=5 under renewal EMA" {
    try std.testing.expectEqual(@as(u32, 5), DeepSeek41Engine.capFitq2AutoDraftK(5, true, true));
    try std.testing.expectEqual(@as(u32, 5), DeepSeek41Engine.capFitq2AutoDraftK(7, true, true));
    try std.testing.expectEqual(@as(u32, 2), DeepSeek41Engine.capFitq2AutoDraftK(2, true, true));
    try std.testing.expectEqual(@as(u32, 0), DeepSeek41Engine.capFitq2AutoDraftK(0, true, true));
    try std.testing.expectEqual(@as(u32, 5), DeepSeek41Engine.capFitq2AutoDraftK(5, true, false));
    try std.testing.expectEqual(@as(u32, 5), DeepSeek41Engine.capFitq2AutoDraftK(5, false, true));
}

test "deepseek41 jointDraftCap bounds per-slot acceptance depth" {
    try std.testing.expectEqual(@as(usize, 3), DeepSeek41Engine.jointDraftCap(5, 0, 1.0));
    try std.testing.expectEqual(@as(usize, 3), DeepSeek41Engine.jointDraftCap(5, 3, 0.0));
    for (0..6) |limit| {
        for ([_]f64{ 0.0, 0.38, 0.52, 0.83, 0.84, 1.0 }, [_]usize{ 1, 2, 3, 3, 5, 5 }) |rate, expected| {
            try std.testing.expectEqual(@min(limit, expected), DeepSeek41Engine.jointDraftCap(limit, 4, rate));
        }
    }
}

test "deepseek41 seedPrefixSkip preserves rolling window and position" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), seedPrefixSkip(false, 4, 4096, 128));
    try t.expectEqual(@as(usize, 0), seedPrefixSkip(true, 8, 4096, 128));
    try t.expectEqual(@as(usize, 3968), seedPrefixSkip(true, 4, 4096, 128));
    try t.expectEqual(@as(usize, 0), seedPrefixSkip(true, 4, 128, 128));
}
