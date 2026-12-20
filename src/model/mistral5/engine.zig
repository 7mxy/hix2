//! Continuous-batching `EngineBackend` for Mistral-5-Nano (`Mistral5ForCausalLM`):
//! - TP=1/2/4 across HI2 v6.2 + QAD and Native zero-requant MXFP4 checkpoints
//! - Chunked prefill + batched AQL-graph decode (`c=1..8`)
//! - Strict zero-eager decode enforcement via `aql_graph.GraphCaptureSink`
//! - Optional MTP speculative decode (`mtp_layers.0`) with banked zero-copy GDP rollback

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const model_config = @import("../../loader/model_config.zig");
const backend_mod = @import("../backend.zig");
const api = @import("../../server/openai_anthropic.zig");
const mm = @import("../../server/multimodal_decode.zig");
const runner_mod = @import("runner.zig");
const dsa_kvstream = @import("dsa_kvstream.zig");
const types = @import("types.zig");
const weights_mod = @import("weights.zig");
const prof_mod = @import("../../sched/prof.zig");

pub const max_batch_slots: usize = 8;

pub const EngineConfig = struct {
    max_seq_len: u32 = 131_072,
    max_chunk: u32 = 512,
    max_active_seqs: usize = 4,
    served_model_name: []const u8 = "mistral5-nano",
    kv_mode: types.KvCacheMode = .fp16,
    kv_pool_blocks: u32 = 0,
    kv_resident_tokens: u32 = 0,
    enforce_min_safe_ring: bool = true,
    use_mtp: bool = true,
    mtp_swap_order: bool = true,
    enforce_zero_eager_decode: bool = false,
    weights_vram_budget: usize = 0,
    scratch_vram_budget: usize = 0,
    kv_vram_budget: usize = 0,
};

pub const VramBreakdown = struct {
    weights_bytes: u64,
    scratch_bytes: u64,
    gdp_per_slot_bytes: u64,
    kv_pool_bytes: u64,
    kv_stream_vram_bytes: u64 = 0,
    kv_host_bytes: u64 = 0,
    kv_ring_slots: u32 = 0,
    kv_stream_active: bool = false,
    kv_pool_blocks: u32,
    kv_per_slot_bytes: u64,
    total_bytes: u64,
};

pub fn estimateGdpBytesPerSlot(
    mc: *const model_config.ModelConfig,
    n_gdp: u32,
    has_mtp: bool,
    max_seq_len: u32,
    tp_world: u32,
) u64 {
    const h_loc: u64 = mc.gdp_n_v_heads / tp_world;
    const gdp_bank_bytes: u64 =
        h_loc * 128 * 3 * 2 +
        h_loc * 3 * 128 * 3 * 2 +
        h_loc * 3 * 64 * 3 * 2 +
        h_loc * 64 * 128 * 4;
    const gdp_tot: u64 = @as(u64, n_gdp) * types.GDP_BANKS * gdp_bank_bytes;
    const max_blocks: u64 = std.math.divCeil(u32, max_seq_len, types.KV_BLOCK_SIZE) catch unreachable;
    const bt_bytes: u64 = @max(@as(u64, 256), max_blocks * 4);
    const mtp_h: u64 = if (has_mtp) @as(u64, mc.hidden_size) * 2 + 256 else 0;
    return std.mem.alignForward(u64, gdp_tot + bt_bytes + mtp_h + 4096, 4096);
}

pub fn kvPoolBlockBytesTotal(
    mc: *const model_config.ModelConfig,
    n_dsa: u32,
    has_mtp: bool,
    kv_mode: types.KvCacheMode,
) u64 {
    const n_dsa_all: u64 = n_dsa + @as(u64, if (has_mtp) 1 else 0);
    return n_dsa_all * (types.kvPoolBlockBytes(kv_mode, mc.head_dim) * 2 + types.kvPoolBlockBytes(kv_mode, mc.dsa_head_dim));
}

pub fn kvIdxPoolBlockBytesTotal(
    mc: *const model_config.ModelConfig,
    n_dsa: u32,
    has_mtp: bool,
    kv_mode: types.KvCacheMode,
) u64 {
    const n_dsa_all: u64 = n_dsa + @as(u64, if (has_mtp) 1 else 0);
    return n_dsa_all * types.kvPoolBlockBytes(kv_mode, mc.dsa_head_dim);
}

pub fn effectivePoolBlocks(max_seq_len: u32, max_active_seqs: usize, kv_pool_blocks: u32) u32 {
    const min_blocks = std.math.divCeil(u32, max_seq_len, types.KV_BLOCK_SIZE) catch unreachable;
    if (kv_pool_blocks > 0) return kv_pool_blocks;
    return min_blocks * @as(u32, @intCast(@max(@as(usize, 1), max_active_seqs)));
}

pub fn estimateKvBytesPerSlot(
    mc: *const model_config.ModelConfig,
    n_gdp: u32,
    n_dsa: u32,
    has_mtp: bool,
    max_seq_len: u32,
    tp_world: u32,
) u64 {
    const gdp_b = estimateGdpBytesPerSlot(mc, n_gdp, has_mtp, max_seq_len, tp_world);
    const n_dsa_all: u64 = n_dsa + @as(u64, if (has_mtp) 1 else 0);
    const dsa_tot: u64 = n_dsa_all * max_seq_len * types.kvDsaLayerBytesPerToken(.fp16, mc.head_dim, mc.dsa_head_dim);
    return std.mem.alignForward(u64, gdp_b + dsa_tot, 4096);
}

pub fn estimateScratchBytes(
    mc: *const model_config.ModelConfig,
    max_m: u32,
    max_seq_len: u32,
    tp_world: u32,
) u64 {
    const m: u64 = max_m;
    const H: u64 = mc.hidden_size;
    const S: u64 = mc.wide_residual_streams;
    const gdp_h: u64 = mc.gdp_n_v_heads / tp_world;
    const dsa_qh: u64 = mc.num_attention_heads / tp_world;
    const hd: u64 = mc.head_dim;
    const top_k: u64 = mc.num_experts_per_tok;
    const e_hid_loc: u64 = mc.intermediate_size / tp_world;
    const d_dense_loc: u64 = mc.d_rel / tp_world;
    const l_lat: u64 = mc.moe_latent_dim;
    const n_exp: u64 = mc.n_routed_experts;
    const vocab_loc: u64 = mc.vocab_size / tp_world;
    const max_i8_k: u64 = @max(H, @max(d_dense_loc, @max(dsa_qh * hd, @max(mc.shared_expert_intermediate_size / tp_world, @max(gdp_h * 64, l_lat)))));
    const moe_i8_k: u64 = @max(l_lat, e_hid_loc);
    const max_logits: u64 = 16;
    const dsa_dec_m: u64 = @min(m, 16);

    const perm_raw: u64 =
        m * 4 +
        m * S * H * 2 +
        m * H * 2 +
        m * H * 2 +
        m * @max(d_dense_loc, mc.shared_expert_intermediate_size / tp_world) * 2 +
        @max(m * max_i8_k, m * top_k * moe_i8_k) +
        m * top_k * 4 +
        m * H * 2 +
        m * H * 2 +
        max_logits * (H * 2 + vocab_loc * 4 + 64 * 8 + 16) +
        (m + 1) * 3 * H * 2 +
        4 * 1024 * 1024;
    const gdp_raw: u64 =
        m * gdp_h * (128 + 3 * 128 + 3 * 64 + 64 + 1 + 3 + 64) * 2 +
        m * gdp_h * (128 * 2 + 3 * 128 * 2 + 3 * 64 * 2 + 4 * 128 * 4 + 16 * 4 + 64 * 4) +
        4096;
    const dsa_raw: u64 =
        m * (dsa_qh * hd * 2 + hd * 2 + hd * 2 + mc.dsa_n_heads * mc.dsa_head_dim * 2 + mc.dsa_head_dim * 2 + mc.dsa_n_heads * 2) +
        32 * @as(u64, max_seq_len) * 4 +
        m * mc.dsa_topk * 4 +
        dsa_dec_m * dsa_qh * 16 * hd * 4 +
        dsa_dec_m * dsa_qh * 16 * 4 +
        m * dsa_qh * hd * 2 +
        4096;
    const moe_raw: u64 =
        m * (n_exp * 2 + top_k * 4 + top_k * 4 + top_k * e_hid_loc * 2 + top_k * l_lat * 2 + l_lat * 2) +
        (m * top_k + n_exp * 32 + 64) * 16 +
        4096;
    const raw: u64 = perm_raw + @max(gdp_raw, @max(dsa_raw, moe_raw)) + 8 * 1024 * 1024;
    return std.mem.alignForward(u64, raw, 4096);
}

pub fn estimateVramBreakdown(
    info: *const weights_mod.PackVramInfo,
    cfg: EngineConfig,
    tp_world: u32,
) VramBreakdown {
    const gdp_per = estimateGdpBytesPerSlot(&info.mc, info.n_gdp, info.has_mtp, cfg.max_seq_len, tp_world);
    const sc = estimateScratchBytes(&info.mc, cfg.max_chunk, cfg.max_seq_len, tp_world);
    const pool_blks = effectivePoolBlocks(cfg.max_seq_len, cfg.max_active_seqs, cfg.kv_pool_blocks);
    const n_dsa_all: usize = @as(usize, info.n_dsa) + @as(usize, if (info.has_mtp) 1 else 0);
    var pool_bytes: u64 = 0;
    var stream_vram: u64 = 0;
    var host_bytes: u64 = 0;
    var ring_slots: u32 = 0;
    const stream_active = (cfg.kv_resident_tokens > 0);
    if (!stream_active) {
        const blk_b = kvPoolBlockBytesTotal(&info.mc, info.n_dsa, info.has_mtp, cfg.kv_mode);
        pool_bytes = std.mem.alignForward(u64, @as(u64, pool_blks) * blk_b + 65_536, 4096);
    } else {
        const idx_b = kvIdxPoolBlockBytesTotal(&info.mc, info.n_dsa, info.has_mtp, cfg.kv_mode);
        const idx_pool_bytes = std.mem.alignForward(u64, @as(u64, pool_blks) * idx_b + 65_536, 4096);
        const min_safe = dsa_kvstream.computeMinSafeRingSlots(cfg.max_active_seqs, info.mc.dsa_topk, pool_blks);
        const n_ring = dsa_kvstream.computeEffectiveRingSlots(cfg.kv_resident_tokens, pool_blks, min_safe, cfg.enforce_min_safe_ring);
        const plan = dsa_kvstream.planFromParams(info.mc.head_dim, n_dsa_all, cfg.kv_mode, pool_blks, n_ring);
        pool_bytes = idx_pool_bytes + plan.vram_total_bytes;
        stream_vram = plan.vram_total_bytes;
        host_bytes = plan.host_total_bytes;
        ring_slots = @intCast(n_ring);
    }
    const kv_tot = gdp_per * @as(u64, cfg.max_active_seqs) + pool_bytes + 8 * 1024 * 1024;
    const wb = info.weights_bytes_per_rank;
    const kv_per_equiv = gdp_per + pool_bytes / @max(@as(u64, 1), cfg.max_active_seqs);
    return .{
        .weights_bytes = wb,
        .scratch_bytes = sc,
        .gdp_per_slot_bytes = gdp_per,
        .kv_pool_bytes = pool_bytes,
        .kv_stream_vram_bytes = stream_vram,
        .kv_host_bytes = host_bytes,
        .kv_ring_slots = ring_slots,
        .kv_stream_active = stream_active,
        .kv_pool_blocks = pool_blks,
        .kv_per_slot_bytes = kv_per_equiv,
        .total_bytes = wb + sc + kv_tot,
    };
}

pub fn computePoolBlocksForBudget(
    info: *const weights_mod.PackVramInfo,
    cfg: EngineConfig,
    tp_world: u32,
    budget_bytes: u64,
) u32 {
    const gdp_per = estimateGdpBytesPerSlot(&info.mc, info.n_gdp, info.has_mtp, cfg.max_seq_len, tp_world);
    const sc = estimateScratchBytes(&info.mc, cfg.max_chunk, cfg.max_seq_len, tp_world);
    const overhead = info.weights_bytes_per_rank + sc + gdp_per * @as(u64, cfg.max_active_seqs) + 8 * 1024 * 1024;
    if (budget_bytes <= overhead) return 0;
    const rem_pool_aligned = (budget_bytes - overhead) & ~@as(u64, 4095);
    if (rem_pool_aligned <= 65_536) return 0;
    const min_blks: u64 = std.math.divCeil(u32, cfg.max_seq_len, types.KV_BLOCK_SIZE) catch unreachable;
    const max_useful: u64 = min_blks * @as(u64, @max(@as(usize, 1), cfg.max_active_seqs));
    if (cfg.kv_resident_tokens == 0) {
        const blk_b = kvPoolBlockBytesTotal(&info.mc, info.n_dsa, info.has_mtp, cfg.kv_mode);
        if (blk_b == 0) return 0;
        const fit: u64 = (rem_pool_aligned - 65_536) / blk_b;
        return @intCast(@min(fit, max_useful));
    }

    const n_dsa_all: usize = @as(usize, info.n_dsa) + @as(usize, if (info.has_mtp) 1 else 0);
    const min_safe = dsa_kvstream.computeMinSafeRingSlots(cfg.max_active_seqs, info.mc.dsa_topk, @intCast(max_useful));
    const n_ring = dsa_kvstream.computeEffectiveRingSlots(cfg.kv_resident_tokens, @intCast(max_useful), min_safe, cfg.enforce_min_safe_ring);
    const ring_plan = dsa_kvstream.planFromParams(info.mc.head_dim, n_dsa_all, cfg.kv_mode, 1, n_ring);
    const stream_fixed = 65_536 + ring_plan.vram_total_bytes + 4096;
    if (rem_pool_aligned <= stream_fixed) return 0;
    const idx_blk_b = kvIdxPoolBlockBytesTotal(&info.mc, info.n_dsa, info.has_mtp, cfg.kv_mode);
    const map_per_blk: u64 = @as(u64, n_dsa_all) * @sizeOf(i32);
    const per_blk_vram = idx_blk_b + map_per_blk;
    if (per_blk_vram == 0) return 0;
    const vram_fit: u64 = (rem_pool_aligned - stream_fixed) / per_blk_vram;

    var host_fit: u64 = max_useful;
    if (dsa_kvstream.readLinuxMemAvailableBytes()) |avail_ram| {
        const headroom: u64 = @min(avail_ram / 4, 16 * 1024 * 1024 * 1024);
        const host_per_rank_budget: u64 = (avail_ram -| headroom) / @max(@as(u64, 1), tp_world);
        const host_per_blk: u64 = @as(u64, n_dsa_all) * dsa_kvstream.blockPairBytes(info.mc.head_dim, cfg.kv_mode);
        if (host_per_blk > 0) host_fit = host_per_rank_budget / host_per_blk;
    }
    return @intCast(@min(@min(vram_fit, host_fit), max_useful));
}

const Waiting = struct {
    req_id: u64,
    prompt_tokens: []u32,
    orig_prompt_len: usize,
    prior_generated: usize = 0,
    sampling: util.sampling.SamplingParams,
    eos_token_id: ?u32,
};

const Slot = struct {
    seq: types.SeqSlot,
    in_use: bool = false,
    req_id: u64 = 0,
    history: std.ArrayList(u32) = .empty,
    sampling: util.sampling.SamplingParams = .{},
    eos_token_id: ?u32 = null,
    orig_prompt_len: usize = 0,
    prompt_len: usize = 0,
    processed_pos: usize = 0,
    generated_count: usize = 0,
    pending_tok: u32 = 0,
    has_draft: bool = false,
    mtp_kv_valid: bool = true,
    draft_tok: u32 = 0,
};

pub const Mistral5Engine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: EngineConfig,
    info: weights_mod.PackVramInfo,
    rn: runner_mod.Runner,
    slots: []Slot,
    waiting: std.ArrayList(Waiting) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,
    eos: backend_mod.EosSet = .{},
    active_mtp: bool = false,
    prefer_prefill: bool = false,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    total_mtp_drafted: u64 = 0,
    total_mtp_accepted: u64 = 0,
    prof: ?*prof_mod.ProfSession = null,

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        topo: hal.TopologyInfo,
        dev_indices: []const u32,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg_in: EngineConfig,
    ) !*Mistral5Engine {
        const tp_world: u32 = @intCast(dev_indices.len);
        const info = try weights_mod.readPackVramInfo(allocator, pack_path, tp_world);
        var cfg = cfg_in;
        cfg.max_active_seqs = std.math.clamp(cfg.max_active_seqs, 1, max_batch_slots);
        cfg.kv_pool_blocks = effectivePoolBlocks(cfg.max_seq_len, cfg.max_active_seqs, cfg.kv_pool_blocks);
        const br = estimateVramBreakdown(&info, cfg, tp_world);
        const w_budget: usize = if (cfg.weights_vram_budget > 0) cfg.weights_vram_budget else @intCast(br.weights_bytes);
        const s_budget: usize = if (cfg.scratch_vram_budget > 0) cfg.scratch_vram_budget else @intCast(br.scratch_bytes);
        const k_budget: usize = if (cfg.kv_vram_budget > 0)
            cfg.kv_vram_budget
        else
            @intCast(br.gdp_per_slot_bytes * cfg.max_active_seqs + (br.kv_pool_bytes - br.kv_stream_vram_bytes) + 8 * 1024 * 1024);

        const eng = try allocator.create(Mistral5Engine);
        errdefer allocator.destroy(eng);

        var rn = try runner_mod.Runner.init(
            allocator,
            io,
            device,
            topo,
            dev_indices,
            hsaco_dir,
            mem_kind,
            pack_path,
            cfg.max_chunk,
            cfg.max_seq_len,
            cfg.kv_mode,
            cfg.kv_pool_blocks,
            cfg.kv_resident_tokens,
            cfg.max_active_seqs,
            cfg.enforce_min_safe_ring,
            w_budget,
            s_budget,
            k_budget,
        );
        errdefer rn.deinit();
        rn.enforce_zero_eager_decode = cfg.enforce_zero_eager_decode;

        if (rn.ranks[0].w.mtp != null) {
            for (rn.ranks) |*rk| {
                rk.w.mtp.?.swap_order = cfg.mtp_swap_order;
            }
        }

        const slots = try allocator.alloc(Slot, cfg.max_active_seqs);
        errdefer allocator.free(slots);
        var alloc_slots: usize = 0;
        errdefer for (0..alloc_slots) |si| slots[si].seq.deinit(allocator);

        for (slots) |*sl| {
            const seq = try runner_mod.allocSeqSlot(allocator, device, rn.ranks, cfg.max_seq_len);
            sl.* = .{ .seq = seq };
            alloc_slots += 1;
        }

        eng.* = .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .info = info,
            .rn = rn,
            .slots = slots,
            .active_mtp = cfg.use_mtp and (rn.ranks[0].w.mtp != null),
        };
        if (info.mc.eos_token_id) |eid| eng.eos.set(&.{eid});
        const prof_mode = prof_mod.parseProfModeEnv();
        if (prof_mode != .off) {
            if (prof_mod.ProfSession.init(allocator, device, eng.rn.ranks[0].q, prof_mode)) |p| {
                eng.prof = p;
            } else |_| {}
        }
        return eng;
    }

    pub fn deinit(self: *Mistral5Engine) void {
        if (self.rn.ranks.len > 0) {
            if (self.rn.ranks[0].dsa_kv_stream) |*ds| {
                if (ds.snapshotStats()) |st| {
                    std.debug.print(
                        "[hix2-mistral5] dsa_kvstream rank0: slots={d}/{d} lookups={d} hits={d} misses={d} placed={d} hit_rate={d:.4} overflow={} max_ws_blocks={d}\n",
                        .{ ds.cfg.n_ring_slots, ds.cfg.n_host_blocks, st.total_lookups, st.total_hits, st.total_misses, st.total_placed, st.hitRate(), st.any_overflow, st.max_working_set_blocks },
                    );
                } else |_| {}
            }
        }
        if (self.prof) |p| {
            p.deinit(true);
            self.prof = null;
        }
        for (self.waiting.items) |wr| {
            self.allocator.free(wr.prompt_tokens);
        }
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        for (self.slots) |*sl| {
            sl.history.deinit(self.allocator);
            sl.seq.deinit(self.allocator);
        }
        self.allocator.free(self.slots);
        self.rn.deinit();
        self.allocator.destroy(self);
    }

    fn isEos(self: *const Mistral5Engine, sl: *const Slot, tok: u32) bool {
        return self.eos.contains(sl.eos_token_id, tok);
    }

    fn emitToken(self: *Mistral5Engine, sl: *Slot, tok: u32) !void {
        try sl.history.append(self.allocator, tok);
        sl.generated_count += 1;
        const stop_eos = self.isEos(sl, tok);
        const hit_len = (sl.generated_count >= sl.sampling.max_tokens) or (sl.history.items.len >= self.cfg.max_seq_len);
        const finished = stop_eos or hit_len;
        const reason: []const u8 = if (stop_eos) "stop" else if (hit_len) "length" else "";

        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .emit_text = !stop_eos,
            .finished = finished,
            .finish_reason = reason,
            .prompt_tokens = sl.orig_prompt_len,
            .completion_tokens = sl.generated_count,
            .cached_prompt_tokens = 0,
        });
        if (finished) {
            try self.rn.releaseSeqBlocks(&sl.seq);
            sl.in_use = false;
            sl.has_draft = false;
            self.total_requests_completed += 1;
        }
    }

    fn extraBlocksForEndPos(seq: *const types.SeqSlot, max_seq_len: u32, end_pos: u32) u32 {
        const clamped = @min(max_seq_len, end_pos);
        const req_blks = std.math.divCeil(u32, clamped, types.KV_BLOCK_SIZE) catch unreachable;
        return req_blks -| @as(u32, @intCast(seq.blocks.items.len));
    }

    fn admitWaiting(self: *Mistral5Engine) !void {
        while (self.waiting.items.len > 0) {
            var free_slot: ?*Slot = null;
            var reserved_active_blks: u32 = 0;
            for (self.slots) |*sl| {
                if (!sl.in_use) {
                    if (free_slot == null) free_slot = sl;
                } else {
                    const target_end: u32 = @intCast(@min(
                        @as(usize, self.cfg.max_seq_len),
                        @max(sl.prompt_len + 1, sl.processed_pos + 2),
                    ));
                    reserved_active_blks +|= extraBlocksForEndPos(&sl.seq, self.cfg.max_seq_len, target_end);
                }
            }
            const sl = free_slot orelse break;
            const wr0 = self.waiting.items[0];
            const min_need: u32 = @min(self.cfg.max_seq_len, @as(u32, @intCast(wr0.prompt_tokens.len + 1)));
            const need_blks = std.math.divCeil(u32, min_need, types.KV_BLOCK_SIZE) catch unreachable;
            if (self.rn.freeBlocksCount() < need_blks +| reserved_active_blks) break;

            const wr = self.waiting.orderedRemove(0);
            defer self.allocator.free(wr.prompt_tokens);

            try self.rn.releaseSeqBlocks(&sl.seq);
            try runner_mod.resetSeqSlot(self.allocator, self.device, self.rn.ranks, &sl.seq);
            try self.rn.ensureSeqBlocks(&sl.seq, min_need);
            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, wr.prompt_tokens);
            sl.in_use = true;
            sl.req_id = wr.req_id;
            sl.sampling = wr.sampling;
            sl.eos_token_id = wr.eos_token_id;
            sl.orig_prompt_len = wr.orig_prompt_len;
            sl.prompt_len = wr.prompt_tokens.len;
            sl.processed_pos = 0;
            sl.generated_count = wr.prior_generated;
            sl.pending_tok = 0;
            sl.has_draft = false;
            sl.mtp_kv_valid = true;
            sl.draft_tok = 0;
        }
    }

    fn randU01(sl: *const Slot) f64 {
        return if (sl.sampling.temperature > 0.0)
            @floatCast(util.sampling.randU01FromSeed(sl.sampling.seed, sl.generated_count))
        else
            0.0;
    }

    fn sampleSingleRow(self: *Mistral5Engine, sl: *const Slot, row_idx: u32) !u32 {
        return self.rn.sampleStepTokenHost(row_idx, sl.sampling, randU01(sl));
    }

    fn runPrefillChunk(self: *Mistral5Engine, sl: *Slot, chunk_cap: u32) !void {
        const rem = sl.prompt_len - sl.processed_pos;
        const chunk: usize = @min(@as(usize, @min(self.cfg.max_chunk, chunk_cap)), rem);
        const start_pos: u32 = @intCast(sl.processed_pos);
        const is_last = (sl.processed_pos + chunk == sl.prompt_len);
        const want_logits = is_last and (sl.sampling.max_tokens > 0);
        const toks = sl.history.items[sl.processed_pos..][0..chunk];

        const seqs = [_]*types.SeqSlot{&sl.seq};
        const tps = [_][]const u32{toks};
        const t0_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
        if (self.prof) |p| p.beginKernelTraceStep();
        errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
        try self.rn.forwardTokens(&seqs, &tps, false, want_logits, null);

        var y0: u32 = 0;
        if (want_logits) {
            y0 = try self.sampleSingleRow(sl, 0);
        } else {
            try self.rn.syncAll();
        }
        if (self.prof) |p| {
            p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
            p.recordStepEx(prof_mod.nowMonotonicNs() -| t0_ns, 0, 0, 1, chunk, false, false, false, 0);
        }

        // Populate MTP DSA KV cache across the prompt chunk when MTP is enabled
        if (self.active_mtp) {
            const need_pending = (start_pos > 0) and sl.seq.has_mtp_pending;
            const dst_off: u32 = if (need_pending) 1 else 0;
            try self.rn.captureBaseStreamsForMtp(&sl.seq, @intCast(chunk), dst_off, false);
            if (need_pending) {
                _ = try self.rn.forwardMtpBatch(&sl.seq, toks, start_pos - 1, true, false);
            } else if (chunk > 1) {
                _ = try self.rn.forwardMtpBatch(&sl.seq, toks[1..], start_pos, false, false);
            }
            const last_scratch_row: u32 = dst_off + @as(u32, @intCast(chunk)) - 1;
            try self.rn.saveMtpPendingFromScratch(&sl.seq, last_scratch_row);
            if (want_logits) {
                sl.draft_tok = try self.rn.forwardMtpDraftStep(&sl.seq, 0, y0, start_pos + @as(u32, @intCast(chunk)) - 1, true);
                sl.has_draft = true;
            }
        }

        sl.seq.pos += @intCast(chunk);
        sl.processed_pos += chunk;
        self.total_prefill_tokens_computed += chunk;

        if (!is_last) return;
        if (sl.sampling.max_tokens == 0) {
            try self.rn.releaseSeqBlocks(&sl.seq);
            try self.deltas.append(self.allocator, .{
                .req_id = sl.req_id,
                .token_id = 0,
                .emit_text = false,
                .finished = true,
                .finish_reason = "length",
                .prompt_tokens = sl.orig_prompt_len,
                .completion_tokens = 0,
                .cached_prompt_tokens = 0,
            });
            sl.in_use = false;
            sl.has_draft = false;
            self.total_requests_completed += 1;
            return;
        }

        sl.pending_tok = y0;
        try self.emitToken(sl, y0);
    }

    fn runMtpVerifyStep(self: *Mistral5Engine, sl: *Slot) !void {
        const mode: aql_graph.GraphCaptureMode = if (self.cfg.enforce_zero_eager_decode)
            .strict_zero_eager
        else
            .allow_eager_fallback;
        var capture_sink = try aql_graph.GraphCaptureSink.init(mode, true);

        const base_pos = sl.seq.pos;
        const base_bank = sl.seq.active_bank;
        const draft = sl.draft_tok;
        const pair = [2]u32{ sl.pending_tok, draft };
        const seqs = [_]*types.SeqSlot{&sl.seq};
        const tps = [_][]const u32{&pair};

        const t0_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
        if (self.prof) |p| p.beginKernelTraceStep();
        errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
        try self.rn.forwardTokens(&seqs, &tps, true, true, &capture_sink);

        var targets: [2]u32 = undefined;
        try self.rn.argmaxStepTokens(2, &targets);
        if (self.prof) |p| {
            p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
            p.recordStepEx(prof_mod.nowMonotonicNs() -| t0_ns, 0, 1, 0, 0, false, capture_sink.replayed, false, 0);
        }
        self.total_decode_steps += 1;
        self.total_mtp_drafted += 1;

        if (targets[0] == draft) {
            // Accepted both pending_tok (at base_pos) and draft (at base_pos+1)
            self.total_mtp_accepted += 1;
            sl.seq.pos = base_pos + 2;
            sl.seq.active_bank = (base_bank + 1) % @as(u32, types.GDP_BANKS);
            sl.processed_pos += 2;

            try self.emitToken(sl, draft);
            if (sl.in_use) {
                const t1_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
                if (self.prof) |p| p.beginKernelTraceStep();
                errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
                const t1 = targets[1];
                try self.rn.captureBaseStreamsForMtp(&sl.seq, 2, 0, false);
                const pair_mtp = [2]u32{ draft, t1 };
                sl.draft_tok = try self.rn.forwardMtpBatch(&sl.seq, &pair_mtp, base_pos, false, true);
                sl.pending_tok = t1;
                sl.has_draft = true;
                if (self.prof) |p| {
                    p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
                    p.recordStepEx(prof_mod.nowMonotonicNs() -| t1_ns, 0, 1, 0, 0, false, false, false, 0);
                }
                try self.emitToken(sl, t1);
            }
        } else {
            // Rejected draft: base_bank holds exact GDP state after pending_tok (zero rollback!)
            sl.seq.pos = base_pos + 1;
            sl.seq.active_bank = base_bank;
            sl.processed_pos += 1;

            const t0 = targets[0];
            try self.emitToken(sl, t0);
            if (sl.in_use) {
                const t1_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
                if (self.prof) |p| p.beginKernelTraceStep();
                errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
                sl.draft_tok = try self.rn.forwardMtpDraftStep(&sl.seq, 0, t0, base_pos, false);
                sl.pending_tok = t0;
                sl.has_draft = true;
                if (self.prof) |p| {
                    p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
                    p.recordStepEx(prof_mod.nowMonotonicNs() -| t1_ns, 0, 1, 0, 0, false, false, false, 0);
                }
            }
        }
    }

    fn runDecodeBatch(self: *Mistral5Engine, dec: []const *Slot) !void {
        const mode: aql_graph.GraphCaptureMode = if (self.cfg.enforce_zero_eager_decode)
            .strict_zero_eager
        else
            .allow_eager_fallback;
        var capture_sink = try aql_graph.GraphCaptureSink.init(mode, true);

        const n = dec.len;
        var seq_ptrs: [max_batch_slots]*types.SeqSlot = undefined;
        var tok_vals: [max_batch_slots][1]u32 = undefined;
        var tok_slices: [max_batch_slots][]const u32 = undefined;
        var all_greedy = true;

        for (dec, 0..) |sl, i| {
            seq_ptrs[i] = &sl.seq;
            tok_vals[i][0] = sl.pending_tok;
            tok_slices[i] = &tok_vals[i];
            if (sl.sampling.temperature > 0.0 or sl.sampling.top_k == 1 or sl.sampling.top_p < 1.0) {
                all_greedy = false;
            }
        }

        const t0_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
        if (self.prof) |p| p.beginKernelTraceStep();
        errdefer if (self.prof) |p| p.endKernelTraceStep(self.rn.ranks[0].dev_idx, false);
        try self.rn.forwardTokens(seq_ptrs[0..n], tok_slices[0..n], true, true, &capture_sink);

        var out_toks: [max_batch_slots]u32 = @splat(0);
        if (all_greedy) {
            try self.rn.argmaxStepTokens(@intCast(n), out_toks[0..n]);
        } else {
            for (dec, 0..) |sl, i| {
                out_toks[i] = try self.sampleSingleRow(sl, @intCast(i));
            }
        }
        if (self.prof) |p| {
            p.endKernelTraceStep(self.rn.ranks[0].dev_idx, true);
            p.recordStepEx(prof_mod.nowMonotonicNs() -| t0_ns, 0, n, 0, 0, false, capture_sink.replayed, false, 0);
        }
        self.total_decode_steps += 1;

        for (dec, 0..) |sl, i| {
            const old_pos = sl.seq.pos;
            sl.seq.pos += 1;
            sl.processed_pos += 1;
            const nxt = out_toks[i];
            sl.pending_tok = nxt;
            if (self.active_mtp and n == 1 and sl.mtp_kv_valid and sl.sampling.temperature <= 0.0 and sl.processed_pos + 2 < self.cfg.max_seq_len) {
                // Keep MTP KV synchronized when single-seq greedy becomes eligible
                sl.draft_tok = try self.rn.forwardMtpDraftStep(&sl.seq, 0, nxt, old_pos, false);
                sl.has_draft = true;
            } else {
                sl.has_draft = false;
                sl.mtp_kv_valid = false;
            }
            try self.emitToken(sl, nxt);
        }
    }

    pub fn enqueue(
        self: *Mistral5Engine,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: util.sampling.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        if (images.len > 0) return error.UnsupportedMultimodal;
        if (prompt_tokens.len == 0 or prompt_tokens.len >= self.cfg.max_seq_len) return error.PromptTooLong;
        const need_blks = std.math.divCeil(u32, @as(u32, @intCast(prompt_tokens.len + 1)), types.KV_BLOCK_SIZE) catch unreachable;
        if (need_blks > self.rn.kv_pool_blocks) return error.PromptTooLong;

        const rid = self.next_req_id;
        self.next_req_id += 1;
        const copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(copy);
        try self.waiting.append(self.allocator, .{
            .req_id = rid,
            .prompt_tokens = copy,
            .orig_prompt_len = prompt_tokens.len,
            .prior_generated = 0,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
        });
        return rid;
    }

    pub fn cancelRequest(self: *Mistral5Engine, req_id: u64) bool {
        for (self.waiting.items, 0..) |wr, idx| {
            if (wr.req_id == req_id) {
                self.allocator.free(wr.prompt_tokens);
                _ = self.waiting.orderedRemove(idx);
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use and sl.req_id == req_id) {
                self.rn.releaseSeqBlocks(&sl.seq) catch {};
                sl.in_use = false;
                sl.has_draft = false;
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        return false;
    }

    pub fn step(self: *Mistral5Engine) !bool {
        try self.admitWaiting();

        var free_rem: u32 = self.rn.freeBlocksCount();
        var dec_slots: [max_batch_slots]*Slot = undefined;
        var n_dec: usize = 0;
        var pf_slot: ?*Slot = null;
        var any_in_use: bool = false;
        var newest_active: ?*Slot = null;

        for (self.slots) |*sl| {
            if (!sl.in_use) continue;
            any_in_use = true;
            if (newest_active == null or sl.req_id > newest_active.?.req_id) newest_active = sl;
            if (sl.processed_pos < sl.prompt_len) {
                if (pf_slot == null) {
                    const next_need = extraBlocksForEndPos(&sl.seq, self.cfg.max_seq_len, sl.seq.pos + 1);
                    if (next_need <= free_rem) pf_slot = sl;
                }
            } else {
                if (n_dec < max_batch_slots) {
                    const dec_lookahead: u32 = if (self.active_mtp and sl.has_draft) 2 else 1;
                    const need_b = extraBlocksForEndPos(&sl.seq, self.cfg.max_seq_len, sl.seq.pos + dec_lookahead);
                    if (need_b <= free_rem) {
                        free_rem -= need_b;
                        dec_slots[n_dec] = sl;
                        n_dec += 1;
                    }
                }
            }
        }

        if (n_dec == 0 and pf_slot == null) {
            if (!any_in_use) return false;
            // All active slots stalled on shared KV blocks: preempt newest active slot (or finish if un-readmittable).
            if (newest_active) |victim| {
                const re_need_len: u32 = @min(self.cfg.max_seq_len, @as(u32, @intCast(victim.history.items.len + 1)));
                const re_need_blks = std.math.divCeil(u32, re_need_len, types.KV_BLOCK_SIZE) catch unreachable;
                if (re_need_blks > self.rn.kv_pool_blocks) {
                    try self.deltas.append(self.allocator, .{
                        .req_id = victim.req_id,
                        .token_id = 0,
                        .emit_text = false,
                        .finished = true,
                        .finish_reason = "length",
                        .prompt_tokens = victim.orig_prompt_len,
                        .completion_tokens = victim.generated_count,
                        .cached_prompt_tokens = 0,
                    });
                    self.total_requests_completed += 1;
                } else {
                    const full_toks = try self.allocator.dupe(u32, victim.history.items);
                    errdefer self.allocator.free(full_toks);
                    try self.waiting.insert(self.allocator, 0, .{
                        .req_id = victim.req_id,
                        .prompt_tokens = full_toks,
                        .orig_prompt_len = victim.orig_prompt_len,
                        .prior_generated = victim.generated_count,
                        .sampling = victim.sampling,
                        .eos_token_id = victim.eos_token_id,
                    });
                }
                try self.rn.releaseSeqBlocks(&victim.seq);
                victim.in_use = false;
                victim.has_draft = false;
            }
            return self.hasActiveWork();
        }

        if (n_dec > 0 and (pf_slot == null or !self.prefer_prefill)) {
            if (n_dec == 1 and self.active_mtp and dec_slots[0].has_draft and
                dec_slots[0].sampling.temperature <= 0.0 and
                dec_slots[0].processed_pos + 2 < self.cfg.max_seq_len)
            {
                try self.runMtpVerifyStep(dec_slots[0]);
            } else {
                try self.runDecodeBatch(dec_slots[0..n_dec]);
            }
            self.prefer_prefill = (pf_slot != null);
        } else if (pf_slot) |pf| {
            var chunk_cap: u32 = if (n_dec > 0) @min(self.cfg.max_chunk, 512) else self.cfg.max_chunk;
            const avail_toks: u32 = self.rn.freeBlocksCount() *| types.KV_BLOCK_SIZE +
                (@as(u32, @intCast(pf.seq.blocks.items.len)) *| types.KV_BLOCK_SIZE -| pf.seq.pos);
            if (avail_toks > 0) chunk_cap = @min(chunk_cap, avail_toks);
            try self.runPrefillChunk(pf, chunk_cap);
            self.prefer_prefill = false;
        }
        return self.hasActiveWork();
    }

    pub fn takeDeltas(self: *Mistral5Engine, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const slice = try allocator.dupe(backend_mod.TokenDelta, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return slice;
    }

    pub fn hasActiveWork(self: *const Mistral5Engine) bool {
        if (self.waiting.items.len > 0 or self.deltas.items.len > 0) return true;
        for (self.slots) |sl| if (sl.in_use) return true;
        return false;
    }

    pub fn snapshotMetrics(self: *const Mistral5Engine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| {
            active += @intFromBool(sl.in_use);
        }
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = @intCast(self.rn.ranks.len),
            .kv_blocks_total = self.rn.kv_pool_blocks,
            .kv_blocks_free = self.rn.freeBlocksCount(),
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_spec_steps = self.total_mtp_drafted,
            .total_spec_proposed = self.total_mtp_drafted,
            .total_spec_accepted = self.total_mtp_accepted,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
            .total_radix_hits = 0,
        };
    }

    pub fn modelInfo(self: *const Mistral5Engine) backend_mod.ModelInfo {
        return .{
            .arch = .mistral5,
            .quant_format = self.info.mc.quant_format,
            .chat_template = .mistral5,
            .vocab_size = self.info.mc.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .is_real_weights = true,
            .eos_token_ids = self.eos.ids,
            .eos_token_count = self.eos.count,
        };
    }

    pub fn clearRadixCache(self: *Mistral5Engine) void {
        _ = self;
    }

    pub fn setEosTokens(self: *Mistral5Engine, ids: []const u32) void {
        self.eos.set(ids);
    }

    pub fn formatProfileJson(self: *const Mistral5Engine, allocator: std.mem.Allocator) !?[]u8 {
        const p = self.prof orelse return null;
        return try p.formatJsonAlloc(allocator);
    }

    pub fn snapshotKvStreamStats(self: *Mistral5Engine) !?dsa_kvstream.Stats {
        if (self.rn.ranks.len == 0) return null;
        if (self.rn.ranks[0].dsa_kv_stream) |*ds| {
            return try ds.snapshotStats();
        }
        return null;
    }

    pub fn profSessionOpaque(self: *const Mistral5Engine) ?*anyopaque {
        return if (self.prof) |p| @ptrCast(p) else null;
    }

    pub fn backend(self: *Mistral5Engine) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(Mistral5Engine, self);
    }
};
