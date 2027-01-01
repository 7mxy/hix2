//! DeepSeek-V4.1 unified forward runner (Metal + RDNA `HI2 v6.x` and native `MXFP4`/`MXFP8`).
//!
//! Shares one orchestration path for Delayed mHC, YaRN tail RoPE, SWA-128 + 2:1
//! compressed KV/Indexer sparse MLA, top-k MoE (resident, TP, EP, or 3-tier
//! paged offload), and BF16/F16 dense LM head + argmax across Metal and RDNA GPUs.

const std = @import("std");
const FitqTrace = @import("fitq2_trace.zig");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const kernel_bundle = @import("../../hal/kernel_bundle.zig");
const arch_spec = @import("../../gpu/arch_spec.zig");
const hi2_cache_hint = @import("../../gpu/hi2_cache_hint.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const kv_pager = @import("../../mem/kv_pager.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const prof_mod = @import("../../sched/prof.zig");
const cpu_tail_mod = @import("../../cpu/cpu_tail.zig");
const cold_expert_v7 = @import("../../cpu/cold_expert_v7.zig");
const cpu_isa_mod = @import("../../cpu/isa.zig");
const hybrid_deque_mod = @import("../../cpu/hybrid_deque.zig");
const ebpf_monitor = @import("../../sched/ebpf_monitor.zig");
const expert_profile_mod = @import("../../sched/expert_profile.zig");
const sparse_bypass = @import("../../sched/sparse_bypass.zig");
const tp_group_mod = @import("../../sched/p2p_tp.zig");
const model_config = @import("../../loader/model_config.zig");
const glp = @import("../../loader/glp.zig");
const fitq_loader_common = @import("../../loader/fitq_loader_common.zig");
const ds41_cfg = @import("config.zig");
const glp_runtime = @import("../glp_runtime.zig");
const dense_gemm_mod = @import("../dense_gemm.zig");
const engram_mod = @import("engram.zig");
const fitq2_projection = @import("fitq2_projection.zig");
const fitq2_twopass = @import("../fitq2_twopass.zig");
const fitq2_experts = @import("fitq2_experts.zig");
pub const megakernel = @import("megakernel.zig");
const mla_kvstream = @import("mla_kvstream.zig");
const mtp_mod = @import("mtp.zig");
const weights_mod = @import("weights.zig");
const trellismx_mod = @import("trellismx.zig");
const test_ops = @import("test_ops.zig");

const VramArena = arena_mod.VramArena;
const VramSlice = arena_mod.VramSlice;

pub const indexer_sub_chunk: u32 = 64;

pub const RunnerConfig = struct {
    max_seq_len: u32 = 262_144,
    max_chunk: u32 = 2048,
    prefill_span: u32 = 0,
    prefill_nax_min_m: u32 = 16,
    nax_row_chunk: u32 = 5120,
    allow_no_engram: bool = false,
    kv_resident_tokens: u32 = 0,
    kv_i8: bool = false,
    kv_mode: kv_pager.KvCacheMode = .fp16,
    enforce_zero_eager_decode: bool = false,
    min_verify_logits_cap: u32 = 1,
    fitq2_index_scratch: bool = false,
    allow_tail_borrow: bool = true,
};

// The i8 scorer consumes persistent quantized keys and f32 scales. Only
// projection, normalization, RoPE and quantization need the new f16 rows.
// Use the same opt-in for the serving floor and per-rank allocation.
pub fn fitq2IndexScratch(mc: *const model_config.ModelConfig, tp: usize, fitq2: bool, kfd: bool, ring: u32, kv_i8: bool) bool {
    return tp == 4 and fitq2 and kfd and ring == 0 and !kv_i8 and
        mc.indexer_head_dim == 128 and mc.indexer_n_heads == 32 and
        util.env.getDsv41I8IdxMode() != .off and
        util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_INDEX_SCRATCH") orelse "0");
}

fn indexProjectionRows(rcfg: RunnerConfig, cap: usize) usize {
    return if (rcfg.fitq2_index_scratch) @min(cap, @as(usize, rcfg.max_chunk) + 8) else cap;
}

fn indexProjectionOffset(scratch_rows: u32, row: u32, count: u32, cap: u32, dim: u32) !u64 {
    if (scratch_rows == 0) return @as(u64, row) * dim * 2;
    if (row > cap or count > cap - row or count > scratch_rows) return error.InvalidArgs;
    return 0;
}

pub fn resolveIndexerSubChunk(
    spec: arch_spec.ArchSpec,
    mc: *const model_config.ModelConfig,
    max_seq_len: u32,
    max_chunk: u32,
) u32 {
    return mla_kvstream.deriveIndexerSubChunk(spec, Runner.maxCompressedLen(mc, max_seq_len), max_chunk, 0);
}

pub fn allowTailBorrow(
    max_active_seqs: usize,
    tp_world: usize,
    max_chunk: u32,
    is_kfd_fitq2: bool,
    prompt_tail_enabled: bool,
    tail_cone_enabled: bool,
) bool {
    return max_active_seqs >= 2 and tp_world == 4 and max_chunk == 4096 and
        is_kfd_fitq2 and prompt_tail_enabled and tail_cone_enabled;
}

/// Whether `forwardSharedTails` / `pairedPrefixes` borrow `cand_mask_va + 320 MiB` (`704 MiB`).
/// Restricted strictly to `max_seq_len == 262144` with `m == 4096` and `max_comp_len >= 262144`.
pub fn candMaskNeedsTailBorrow(is_metal: bool, max_seq_len: u32, m: usize, max_comp_len: usize) bool {
    return !is_metal and max_seq_len == 262144 and m == 4096 and max_comp_len >= 262144;
}

/// Compute per-rank dense `cand_mask_va` allocation size in bytes.
/// When compact candidate lists (`cand_idx_va` / `cand_cnt_va` + `indexer_score_i8_compact`)
/// guarantee no dense `cand_mask` consumer runs, return `0` bytes to eliminate the
/// `2-4 GiB/rank` blowup at `1M-2M` ctx — unless `candMaskNeedsTailBorrow` requires the
/// `1024 MiB` region aliased by `forwardSharedTails` / `pairedPrefixes`.
pub fn candMaskAllocBytes(
    is_metal: bool,
    compact_only: bool,
    max_seq_len: u32,
    m: usize,
    max_comp_len: usize,
) usize {
    if (candMaskNeedsTailBorrow(is_metal, max_seq_len, m, max_comp_len)) {
        return m * max_comp_len;
    }
    if (compact_only) return 0;
    return m * max_comp_len;
}

/// Active `selected_slots` count derived from `mc.index_source_layer_ids_len`
/// (conservatively `16` when unset), matching `config.indexSourceSlotForLayer`.
pub fn activeIndexSourceSlots(mc: *const model_config.ModelConfig) usize {
    if (mc.index_source_layer_ids_len == 0) return 16;
    return @min(@as(usize, mc.index_source_layer_ids_len), 16);
}

/// True when every Engram layer executes strictly before `candidate_source_layer_id`
/// and tail borrowing (`pairedPrefixes`) cannot interleave lanes across that boundary,
/// so `cand_idx_va` and the Engram working buffers (`emb`, `kv`, `kv_shard`) are
/// strictly disjoint in time and may share one arena allocation.
pub fn canAliasEngramAndCand(
    mc: *const model_config.ModelConfig,
    has_engram: bool,
    allow_tail_borrow: bool,
    cand_idx_cap: usize,
) bool {
    if (!has_engram or allow_tail_borrow or cand_idx_cap == 0 or mc.candidate_source_layer_id < 0) return false;
    const cand_src: u32 = @intCast(mc.candidate_source_layer_id);
    if (mc.engram_layer_ids_len > 0) {
        if (mc.engram_layer_ids_len > mc.engram_layer_ids.len) return false;
        for (mc.engram_layer_ids[0..mc.engram_layer_ids_len]) |lid| {
            if (lid >= cand_src) return false;
        }
        return true;
    }
    if (mc.engram_layer_mask == 0) return false;
    const highest_engram: u32 = 63 - @as(u32, @clz(mc.engram_layer_mask));
    return highest_engram < cand_src;
}

/// Derive the token sub-chunk size for fused mHC gates + pre_mix + rmsnorm so the
/// residual stream (`m * hc * hidden * sizeof(elem)`) stays inside the device LLC
/// across consecutive reads (preventing L3 thrashing at e.g. m=2048 on 128 MiB V620).
pub fn deriveMhcNormSubChunk(
    spec: arch_spec.ArchSpec,
    m_tokens: u32,
    hc: u32,
    hidden: u32,
    res_is_f32: bool,
) u32 {
    if (m_tokens <= 1 or hc == 0 or hidden == 0) return @max(m_tokens, 1);
    const elem_bytes: u64 = if (res_is_f32) 4 else 2;
    const per_tok: u64 = @as(u64, hc) * @as(u64, hidden) * elem_bytes;
    const budget: u64 = spec.llcThresholdBytes();
    const fit_u64: u64 = budget / @max(per_tok, 1);
    if (fit_u64 >= m_tokens) return m_tokens;
    const wave_sz: u32 = @max(spec.wave_size, 1);
    const fit: u32 = @intCast(fit_u64);
    if (fit >= wave_sz) return (fit / wave_sz) * wave_sz;
    return @max(@as(u32, 1), fit);
}

pub const IdxTokenShard = struct {
    m_chunk: u32,
    m_start: u32,
    m_loc: u32,
};

pub const comp_idx_shard_min_m: u32 = 64;
pub const comp_idx_shard_min_c_rows: u32 = 4096;
pub const decode_idx_row_shard_max_m: u32 = 48;
pub const decode_idx_row_shard_max_ctx: u32 = 262_144;
pub const decode_idx_pos_shard_min_ctx: u32 = 200_000;
pub const mat_kv_min_ctx: u32 = 4096;
pub const mat_kv_max_ctx: u32 = 65_536;
pub const mhc_gates_shard_min_m: u32 = 64;
pub const mhc_gates_cols: usize = 24;
pub const max_engram_span_bufs: usize = 8;

/// Issue #307 gate: materialize selected compressed latents once per verify step when
/// multiple KV-sharing consumer layers read the same source selection on TP=4.
pub fn shouldMaterializeSharedKv(
    is_metal: bool,
    world: usize,
    m_tokens: u32,
    total_ctx: u32,
    n_consumers: usize,
    head_dim: u32,
    has_mat_buf: bool,
) bool {
    if (is_metal or world != 4 or !has_mat_buf or head_dim != 512 or n_consumers < 2) return false;
    if (m_tokens < 2 or m_tokens > 8) return false;
    return total_ctx >= mat_kv_min_ctx and total_ctx <= mat_kv_max_ctx;
}

/// Issue #308 Part A gate: verify-batch query-row indexer sharding on TP=4 (2..48 rows, ctx <= 262K).
pub fn shouldShardDecodeIdxQueryRows(
    is_metal: bool,
    world: usize,
    has_tp_group: bool,
    is_graph_capture: bool,
    is_index_source: bool,
    m_tokens: u32,
    total_ctx: u32,
    max_c_rows: u32,
    has_shard_buf: bool,
) bool {
    if (is_metal or world != 4 or !has_tp_group or is_graph_capture or !is_index_source or !has_shard_buf) return false;
    if (m_tokens < 2 or m_tokens > decode_idx_row_shard_max_m) return false;
    if (total_ctx > decode_idx_row_shard_max_ctx) return false;
    return max_c_rows >= comp_idx_shard_min_c_rows;
}

/// Issue #308 Part B gate: single-token position-sharded indexer scoring on TP=4 (ctx >= 200K).
pub fn shouldShardDecodeIdxPositions(
    is_metal: bool,
    world: usize,
    has_tp_group: bool,
    is_graph_capture: bool,
    is_index_source: bool,
    m_tokens: u32,
    total_ctx: u32,
    has_merge_buf: bool,
) bool {
    if (is_metal or world != 4 or !has_tp_group or is_graph_capture or !is_index_source or !has_merge_buf) return false;
    return m_tokens == 1 and total_ctx >= decode_idx_pos_shard_min_ctx;
}

/// Auto-wired narrow INT8 index scorer (from #542 `ab272049`):
/// reuses each packed key across short TP4 FITQ2 verification queries (`m=2..7`).
fn useNarrowIndex(world: usize, rows: u32, heads: u32, dim: u32, budget: u32, masked: bool, capture: bool) bool {
    return world == 4 and rows >= 2 and rows <= 7 and heads == 32 and dim == 128 and
        budget == 512 and !masked and !capture;
}

test "deepseek41 FITQ2 narrow index keeps graph, TP8 and masked routes unchanged" {
    for (2..8) |rows| try std.testing.expect(useNarrowIndex(4, @intCast(rows), 32, 128, 512, false, false));
    for ([_]usize{ 1, 2, 8 }) |world| try std.testing.expect(!useNarrowIndex(world, 6, 32, 128, 512, false, false));
    for ([_]u32{ 0, 1, 8, 64 }) |rows| try std.testing.expect(!useNarrowIndex(4, rows, 32, 128, 512, false, false));
    try std.testing.expect(!useNarrowIndex(4, 6, 32, 128, 512, true, false));
    try std.testing.expect(!useNarrowIndex(4, 6, 32, 128, 512, false, true));
    try std.testing.expect(!useNarrowIndex(4, 6, 16, 128, 512, false, false));
    try std.testing.expect(!useNarrowIndex(4, 6, 32, 64, 512, false, false));
    try std.testing.expect(!useNarrowIndex(4, 6, 32, 128, 256, false, false));
}

pub const IdxPosShard = struct {
    c_start: u32,
    c_len: u32,
};

pub fn computeIdxPosShardRange(max_c_rows: u32, world: usize, rank: usize) IdxPosShard {
    const w: u32 = @intCast(@max(world, 1));
    const r: u32 = @intCast(rank);
    const chunk: u32 = (max_c_rows + w - 1) / w;
    const c_start: u32 = @min(r * chunk, max_c_rows);
    const c_len: u32 = @min(chunk, max_c_rows - c_start);
    return .{ .c_start = c_start, .c_len = c_len };
}

/// Reference total-order merge matching `hix2_ds41_idx_topk_merge_pairs`.
/// Higher score wins; ties break by smaller global id; id < 0 loses; -0.0 == +0.0.
pub fn mergeIdxTopkPairsCpu(
    scores: []const f32,
    ids: []const i32,
    out_ids: []i32,
) void {
    std.debug.assert(scores.len == ids.len);
    const total = scores.len;
    const toKey = struct {
        fn f(s_in: f32) u32 {
            const s: f32 = if (s_in == 0.0) 0.0 else s_in;
            const bits: u32 = @bitCast(s);
            return if ((bits & 0x80000000) != 0) ~bits else (bits ^ 0x80000000);
        }
    }.f;
    var used_buf: [2048]bool = @splat(false);
    std.debug.assert(total <= used_buf.len);
    for (out_ids) |*dst| {
        var best_i: ?usize = null;
        var best_k: u32 = 0;
        var best_id: i32 = -1;
        for (0..total) |i| {
            if (used_buf[i] or ids[i] < 0) continue;
            const ki = toKey(scores[i]);
            const idi = ids[i];
            const beats = if (best_i == null)
                true
            else if (ki != best_k)
                ki > best_k
            else
                idi < best_id;
            if (beats) {
                best_i = i;
                best_k = ki;
                best_id = idi;
            }
        }
        if (best_i) |bi| {
            used_buf[bi] = true;
            dst.* = best_id;
        } else {
            dst.* = -1;
        }
    }
}

pub fn shouldShardMhcGates(
    is_metal: bool,
    world: usize,
    has_tp_group: bool,
    is_graph_capture: bool,
    m_tokens: u32,
    has_shard_buf: bool,
) bool {
    return !is_metal and world > 1 and has_tp_group and !is_graph_capture and m_tokens >= mhc_gates_shard_min_m and has_shard_buf;
}

// Above the last KV owner, any retained output requires the preceding
// 127 rows of the previous layer. Keep 128 per layer and two windows
// beyond that to cover the final SWA state and DSpark taps. Dropping
// multiples of 128 preserves the original row and vector alignment.
fn taperDrop(total: u32, li: usize) u32 {
    if (li < 21 or li >= 40) return 0;
    return (total -| (@as(u32, @intCast(40 - li)) + 2) * 128) / 128 * 128;
}

const TaperShard = struct {
    skip: u32,
    local_start: u32,
    count: u32,

    // Keep the original all-gather partition. Candidate IDs are local to
    // the rank that scored these rows on layer 20, before any trimming.
    fn cut(original: IdxTokenShard, drop: u32) TaperShard {
        const skip = @min(original.m_loc, drop -| original.m_start);
        return .{ .skip = skip, .local_start = (original.m_start + skip) -| drop, .count = original.m_loc - skip };
    }
};

test "prompt-tail tapered upper layers keep complete windows and original candidate owners" {
    for (2688..4097) |len| {
        const total: u32 = @intCast(len);
        var previous: u32 = 0;
        for (20..40) |li| {
            const drop = taperDrop(total, li);
            try std.testing.expect(drop >= previous and drop % 128 == 0);
            if (li > 21) try std.testing.expect(drop >= previous + 127);
            if (li == 20) {
                try std.testing.expectEqual(0, drop);
            } else {
                try std.testing.expect(total - drop >= (40 - li) * 127 + 256);
            }
            var offset: u32 = 0;
            for (0..4) |ri| {
                const orig = computeIdxTokenShard(total, 4, ri);
                const cut = TaperShard.cut(orig, drop);
                if (cut.count == 0) continue;
                try std.testing.expectEqual(offset, cut.local_start);
                try std.testing.expectEqual(drop + offset, orig.m_start + cut.skip);
                try std.testing.expectEqual(orig.m_loc, cut.skip + cut.count);
                offset += cut.count;
            }
            try std.testing.expectEqual(total - drop, offset);
            previous = drop;
        }
    }
}

pub fn computeIdxTokenShard(m_tokens: u32, world: usize, rank: usize) IdxTokenShard {
    const w: u32 = @intCast(@max(world, 1));
    const r: u32 = @intCast(rank);
    const m_chunk: u32 = (m_tokens + w - 1) / w;
    const m_start: u32 = r * m_chunk;
    const m_loc: u32 = if (m_start < m_tokens) @min(m_chunk, m_tokens - m_start) else 0;
    return .{ .m_chunk = m_chunk, .m_start = m_start, .m_loc = m_loc };
}

// With full replicated KV, each rank can index a distinct range of
// query rows. Leave the layer producing candidate masks replicated so
// every subsequent rank can read its own slice of those masks.
fn jointIndexEligible(enabled: bool, world: usize, rows: u32, compressed: u32, is_source: bool) bool {
    return enabled and world == 4 and !is_source and rows >= 8 and rows <= 24 and compressed > 512;
}

// Split the long single-request score and selection only. Compressed
// positions, not the raw context, determine how much work a query has.
fn soloIndexEligible(enabled: bool, world: usize, rows: u32, compressed: u32, end: u32, is_source: bool) bool {
    return enabled and world == 4 and !is_source and rows >= 2 and rows < 8 and
        compressed >= 65536 and end <= 262144;
}

test "FITQ2 batch and solo index guards preserve short, candidate and TP8 fallback" {
    const t = std.testing;
    try t.expect(!soloIndexEligible(false, 4, 6, 65536, 131072, false));
    try t.expect(!soloIndexEligible(true, 4, 6, 65536, 131072, true));
    try t.expect(!soloIndexEligible(true, 4, 6, 65535, 131071, false));
    try t.expect(!soloIndexEligible(true, 4, 6, 131073, 262145, false));
    for ([_]usize{ 1, 2, 8 }) |w| try t.expect(!soloIndexEligible(true, w, 6, 65536, 131072, false));
    for (0..25) |n| {
        const rows: u32 = @intCast(n);
        try t.expectEqual(n >= 2 and n < 8, soloIndexEligible(true, 4, rows, 65536, 131072, false));
        if (n < 2 or n >= 8) continue;
        var seen: u32 = 0;
        for (0..4) |r| {
            const part = computeIdxTokenShard(rows, 4, r);
            if (part.m_loc == 0) continue;
            try t.expectEqual(seen, part.m_start);
            seen += part.m_loc;
        }
        try t.expectEqual(rows, seen);
    }
}

// A query shard may start in the middle of a speculative sequence.
// The candidate mask has a batch-wide pitch even for a short sequence.
// Bound the score scratch by this padded pitch for every row we group.
fn jointIndexSpan(rows: []const BatchSlotRef, first: usize, end: usize, pitch: u32, scores: usize) u32 {
    if (pitch == 0) return 1;
    const limit = @min(end - first, scores / pitch, 6);
    const head = rows[first];
    var n: u32 = 1;
    while (n < limit) : (n += 1) {
        const row = rows[first + n];
        if (row.verify_rows != 0 or row.kv != head.kv or row.start_pos != head.start_pos + n) break;
    }
    return n;
}

test "FITQ2 batch index grouping respects shard boundaries, positions and score pitch" {
    var kv: [2]KvState = undefined;
    var rows: [12]BatchSlotRef = undefined;
    for (0..12) |i| rows[i] = .{
        .kv = &kv[i / 6],
        .start_pos = @intCast(204816 + i),
        .verify_rows = if (i % 6 == 0) 6 else 0,
    };
    for (0..12) |i| {
        for (i + 1..13) |end| {
            for (1..7) |cap| {
                const expected: u32 = @intCast(@min(6 - i % 6, end - i, cap));
                try std.testing.expectEqual(expected, jointIndexSpan(&rows, i, end, 51212, cap * 51212 + 51211));
            }
        }
    }
    rows[6].verify_rows = 0;
    try std.testing.expectEqual(@as(u32, 1), jointIndexSpan(&rows, 5, 12, 10, 60));
    rows[2].start_pos += 1;
    try std.testing.expectEqual(@as(u32, 2), jointIndexSpan(&rows, 0, 12, 10, 60));
}

test "FITQ2 batch query sharding covers partial speculative segments and preserves TP8" {
    try std.testing.expect(!jointIndexEligible(true, 8, 24, 4096, false));
    try std.testing.expect(!jointIndexEligible(false, 4, 24, 4096, false));
    try std.testing.expect(!jointIndexEligible(true, 4, 24, 4096, true));
    try std.testing.expect(!jointIndexEligible(true, 4, 24, 512, false));
    for (8..25) |n| {
        try std.testing.expect(jointIndexEligible(true, 4, @intCast(n), 513, false));
        var seen: usize = 0;
        for (0..4) |rank| {
            const part = computeIdxTokenShard(@intCast(n), 4, rank);
            if (part.m_loc != 0) try std.testing.expectEqual(seen, @as(usize, part.m_start));
            try std.testing.expect(part.m_loc <= part.m_chunk and part.m_chunk <= 6);
            seen += part.m_loc;
        }
        try std.testing.expectEqual(n, seen);
    }
}

pub fn computeSelAllocRows(max_m: usize, world: usize) usize {
    if (world <= 1) return max_m;
    return ((max_m + world - 1) / world) * world;
}

pub fn computeIdxSelShardRows(max_m: usize, world: usize) usize {
    if (world <= 1) return 0;
    return (max_m + world - 1) / world;
}

pub fn computeIdxAllGatherChunks(n_u32_per_rank: usize, max_bytes: usize) usize {
    if (n_u32_per_rank == 0) return 0;
    const max_chunk_u16 = @max(@as(usize, 1), max_bytes / 2);
    const total_u16 = n_u32_per_rank * 2;
    return (total_u16 + max_chunk_u16 - 1) / max_chunk_u16;
}

pub fn shouldShardCompIdx(
    is_metal: bool,
    world: usize,
    has_tp_group: bool,
    is_graph_capture: bool,
    is_index_source: bool,
    m_tokens: u32,
    max_c_rows: u32,
    cand_sharded_for_chunk: bool,
    has_shard_buf: bool,
) bool {
    if (is_metal or world <= 1 or !has_tp_group or is_graph_capture or !is_index_source or !has_shard_buf) return false;
    if (m_tokens < comp_idx_shard_min_m) return false;
    return cand_sharded_for_chunk or (max_c_rows >= comp_idx_shard_min_c_rows);
}

/// Derive dynamic indexer sub-chunk size from actual `scores_va` capacity and the
/// current row stride (`max_c_rows` for dense layers, `cand_idx_cap` for compact layers).
/// Narrow solo-verify row eligibility guard. Keeps current `<= 7` / `d7==8` /
/// `solo9==9` bounds until Wave PR C `.hip` lifts `M=8` kernel caps (`wide_m16_cap`).
pub fn allowSoloVerifyRows(m_tokens: u32, d7_active: bool, solo9: bool, wide_m16_cap: bool) bool {
    if (m_tokens < 2) return false;
    if (m_tokens <= 7) return true;
    if (d7_active and m_tokens == 8) return true;
    if (solo9 and m_tokens == 9) return true;
    return wide_m16_cap and d7_active and m_tokens <= 16;
}

pub fn deriveDynamicIdxSubChunk(
    scores_cap_floats: usize,
    row_stride: u32,
    m_tokens: u32,
    tile_align: u32,
) u32 {
    if (m_tokens <= 1 or row_stride == 0 or scores_cap_floats == 0) return @max(m_tokens, 1);
    const fit_usize = @min(@as(usize, m_tokens), scores_cap_floats / @as(usize, row_stride));
    const fit: u32 = @intCast(@max(@as(usize, 1), fit_usize));
    if (fit == m_tokens) return m_tokens;
    const align_u: u32 = @max(tile_align, 1);
    if (fit >= align_u) return (fit / align_u) * align_u;
    return fit;
}

pub fn selectMlaSplitK(live_cus: u32, n_heads_loc: u32, m_tokens: u32, selected_k: u32, max_split_k: u32) u32 {
    if (m_tokens == 0 or selected_k < 64 or max_split_k <= 1) return 1;
    const head_ctas = (n_heads_loc + 7) / 8;
    const base_ctas = @max(@as(u32, 1), head_ctas * m_tokens);
    // Measured on gfx1030 (131K rows, cold IC, 16w/simd): K=512 M=1 SK=36 hits 20.4us FP16 / 23.5us i8
    // (2.19x-2.27x vs old SK=8); M=8 K=512 SK=18 hits 31.9us / 38.8us (1.30x-1.36x vs SK=9).
    const target = if (m_tokens == 1 and selected_k <= 512)
        @max(@as(u32, 1), (live_cus + 1) / 2)
    else if (m_tokens == 1)
        @max(live_cus, base_ctas)
    else if (selected_k <= 512)
        @max(live_cus * 2, base_ctas)
    else
        @max(live_cus * 4, base_ctas);
    const raw = (target + base_ctas - 1) / base_ctas;
    const by_keys = @max(@as(u32, 1), selected_k / 14);
    return @max(@as(u32, 1), @min(raw, @min(max_split_k, by_keys)));
}

pub fn estimateMlaSplitKMax(n_heads_loc: usize, is_metal: bool) usize {
    if (is_metal) return 16;
    const head_ctas = @max(@as(usize, 1), (n_heads_loc + 7) / 8);
    return @min(@as(usize, 72), @max(@as(usize, 16), (72 + head_ctas - 1) / head_ctas));
}

pub fn kvMainRowBytes(kv_dim: u32, is_i8: bool) u32 {
    return if (is_i8) kv_dim + 4 * (kv_dim / 32) else kv_dim * 2;
}

pub fn isMlaRkvMode(mode: kv_pager.KvCacheMode) bool {
    return switch (mode) {
        .hi2_8b, .hi2_6b, .hi2_5b, .hi2_4b, .hi4_kv, .fp8_e4m3, .fp8_e5m2 => true,
        .fp16, .int8_per32 => false,
    };
}

pub fn isMlaRkvSupported(mode: kv_pager.KvCacheMode, head_dim: u32, rope_dim: u32) bool {
    if (!isMlaRkvMode(mode)) return false;
    if (mode == .fp8_e4m3 or mode == .fp8_e5m2) {
        return head_dim == 512 and rope_dim == 64;
    }
    if (head_dim == 0 or head_dim > 512 or rope_dim >= head_dim) return false;
    const c_dim = head_dim - rope_dim;
    if (mode == .hi4_kv and c_dim < 384) return false;
    return (c_dim & 63) == 0 and (rope_dim & 31) == 0;
}

pub fn kvMainRowBytesForMode(kv_dim: u32, rope_dim: u32, mode: kv_pager.KvCacheMode, is_i8: bool) u32 {
    if (isMlaRkvSupported(mode, kv_dim, rope_dim)) {
        return kv_pager.mlaRkvRowBytes(mode, kv_dim, rope_dim);
    }
    return kvMainRowBytes(kv_dim, is_i8);
}

pub const RKV_SINK_ROWS: usize = 4;

pub fn validateEngramSupport(mc: *const model_config.ModelConfig, allow_no_engram: bool) !void {
    if (allow_no_engram) return;
    if (mc.engram_layer_mask != 0 or mc.engram_layer_ids_len > 0) {
        const max_ngram = if (mc.engram_max_ngram_size > 0) mc.engram_max_ngram_size else ds41_cfg.DeepSeek41Defaults.engram_max_ngram_size;
        const n_heads = if (mc.engram_n_heads > 0) mc.engram_n_heads else ds41_cfg.DeepSeek41Defaults.engram_n_heads;
        const head_dim = if (mc.engram_head_dim > 0) mc.engram_head_dim else ds41_cfg.DeepSeek41Defaults.engram_head_dim;
        if (max_ngram < 2 or n_heads == 0 or
            head_dim == 0 or (head_dim % 32) != 0)
        {
            return error.UnsupportedEngramLayers;
        }
    }
}

pub fn validateRunnerConfigEx(
    mc: *const model_config.ModelConfig,
    allow_no_engram: bool,
    backend_kind: hal.BackendKind,
) !void {
    const is_native_fitq2 = mc.quant_format == .fitq and mc.quant_version == 2 and (backend_kind == .kfd_aql or backend_kind == .metal);
    if (!is_native_fitq2 and !mc.quant_format.isHi2V6() and !mc.quant_format.isMxfp() and !mc.quant_format.isTrellisMx()) {
        return error.UnsupportedQuantMethod;
    }
    try validateEngramSupport(mc, allow_no_engram);
    if (mc.n_routed_experts > 512) {
        return error.UnsupportedModelDimensions;
    }
    for (0..mc.num_hidden_layers) |li| {
        const l: u32 = @intCast(li);
        if (ds41_cfg.isKvSourceLayer(mc, l)) {
            const r = ds41_cfg.compressRatioAt(mc, l);
            if (r != 1 and r != 2) return error.UnsupportedModelDimensions;
        }
    }
}

pub fn validateRunnerConfig(mc: *const model_config.ModelConfig, allow_no_engram: bool) !void {
    return validateRunnerConfigEx(mc, allow_no_engram, .metal);
}

pub const RankKvState = struct {
    arena: VramArena,
    window_va: u64, // [n_layers, window_cap, kv_dim] f16
    main_kv_vas: [16]u64, // [owner][cap, kv_dim] f16, INT8 g32 (576 B/row), or VRAM ring base
    main_kv_i8_vas: [16]u64 = @splat(0),
    main_kv_sc_vas: [16]u64 = @splat(0),
    index_k_vas: [16]u64, // f16 projection, full history unless scratch rows are set
    index_scratch_rows: u32 = 0,
    index_k_i8_vas: [16]u64 = @splat(0), // [owner][cap, idx_dim] i8 (when HIX2_DSV41_I8_IDX != off)
    index_k_sc_vas: [16]u64 = @splat(0), // [owner][cap] f32 (RDNA2) or f16 (Metal)
    partial_kv_vas: [16]u64, // [owner][2, kv_dim] f16
    partial_gate_vas: [16]u64, // [owner][2, kv_dim] f16
    window_backup_va: u64, // [n_layers, MAX_VERIFY, kv_dim] f16
    verify_comp_kv_va: u64, // [n_owners, MAX_VERIFY, kv_dim] f16
    verify_comp_gate_va: u64, // [n_owners, MAX_VERIFY, kv_dim] f16
    cand_rows_va: u64 = 0,
    cand_len_va: u64 = 0,
    topk_ws_va: u64 = 0,
    cand_row_stride: u32 = 0,
    owner_ratios: [16]u32,
    owner_caps: [16]u32 = @splat(0),
    main_kv_is_i8: bool = false,
    main_kv_is_rkv: bool = false,
    kv_mode: kv_pager.KvCacheMode = .fp16,
    main_kv_sink_vas: [16]u64 = @splat(0), // [owner][4, kv_dim] f16 (S4 exact protection for HI2-KV)
    main_kv_row_bytes: u32 = 1024,
    kv_stream: ?mla_kvstream.MlaKvStream = null,
    kv_ring_active: bool = false,

    pub fn usesMainKvStage(self: *const RankKvState) bool {
        return self.main_kv_is_i8 or self.main_kv_is_rkv;
    }
};

pub const KvState = struct {
    ranks: [abi.HIX2_TP_MAX_WORLD]RankKvState = undefined,
    n_ranks: usize = 0,
    is_metal: bool = false,
    // Convenience aliases to rank 0 for single-GPU compatibility:
    arena: VramArena,
    window_va: u64,
    main_kv_vas: [16]u64,
    main_kv_i8_vas: [16]u64 = @splat(0),
    main_kv_sc_vas: [16]u64 = @splat(0),
    index_k_vas: [16]u64,
    index_k_i8_vas: [16]u64 = @splat(0),
    index_k_sc_vas: [16]u64 = @splat(0),
    partial_kv_vas: [16]u64,
    partial_gate_vas: [16]u64,
    window_backup_va: u64,
    verify_comp_kv_va: u64,
    verify_comp_gate_va: u64,
    cand_rows_va: u64 = 0,
    cand_len_va: u64 = 0,
    topk_ws_va: u64 = 0,
    cand_row_stride: u32 = 0,
    owner_ratios: [16]u32,
    n_owners: usize,
    n_layers: u32,
    kv_stride_elems: u32,
    idx_stride_elems: u32,
    max_seq_len: u32,
    window_cap: u32,
    max_verify_tokens: u32,
    main_kv_is_i8: bool = false,
    main_kv_is_rkv: bool = false,
    kv_mode: kv_pager.KvCacheMode = .fp16,
    main_kv_sink_vas: [16]u64 = @splat(0),
    main_kv_row_bytes: u32 = 1024,
    kv_ring_active: bool = false,
    // Holds expert weights instead of a conversation. See Runner.lendKv.
    lent: bool = false,

    // The history rows of one rank. The rolling windows and the verifier's
    // backup rows around them are never lent.
    fn loanRange(self: *const KvState, rank: usize) struct { va: u64, bytes: u64 } {
        const rkv = &self.ranks[rank];
        const va = rkv.main_kv_vas[0];
        std.debug.assert(va > rkv.window_backup_va and va < rkv.verify_comp_kv_va and va % 256 == 0);
        return .{ .va = va, .bytes = rkv.verify_comp_kv_va - va };
    }

    pub fn estimateBytes(mc: *const model_config.ModelConfig, rcfg: RunnerConfig) usize {
        return estimateBytesForArch(mc, rcfg, arch_spec.specFor(.gfx1030), .kfd_aql);
    }

    pub fn ringPerTokKeyBound(n_host_blocks: usize, causal_rows: u32, idx_topk: u32, has_sparse_sel: bool) usize {
        const cap_causal: usize = @min(@as(usize, causal_rows), n_host_blocks);
        return if (has_sparse_sel and sparse_bypass.mlaUseSparse(causal_rows, idx_topk))
            @min(@as(usize, idx_topk), cap_causal)
        else
            cap_causal;
    }

    pub fn ds41CanBypassIndexer(causal_rows: u32, idx_topk: u32) bool {
        return !sparse_bypass.mlaUseSparse(causal_rows, idx_topk);
    }

    /// Returns true when the non-sharded indexer path can skip `wq_b`, RoPE,
    /// i8 quant, and score GEMMs and let `hix2_ds41_indexer_topk_radix` emit
    /// exact identity indices `[0..max_c_rows-1, -1..]` (and `cand=1` when
    /// `is_cand_src` fits inside `cand_topk_blocks`). Matches the exact
    /// score-free early exits in `dsv41_sparse_mla.hip`.
    pub fn ds41ShouldBypassIndexer(
        is_metal: bool,
        check_index: bool,
        has_parity_graph: bool,
        has_radix_topk: bool,
        use_cand: bool,
        is_cand_src: bool,
        prefill_shard: bool,
        max_c_rows: u32,
        idx_topk: u32,
        cand_block_size: u32,
        cand_topk_blocks: u32,
    ) bool {
        if (is_metal or check_index or has_parity_graph or !has_radix_topk) return false;
        if (use_cand or prefill_shard or max_c_rows == 0) return false;
        if (!ds41CanBypassIndexer(max_c_rows, idx_topk)) return false;
        if (is_cand_src) {
            if (cand_block_size == 0) return false;
            const nblocks = (max_c_rows + cand_block_size - 1) / cand_block_size;
            if (nblocks > cand_topk_blocks) return false;
        }
        return true;
    }

    pub fn ringSubBatchTokens(n_ring_slots: usize, per_tok_keys: usize, m_tokens: u32) error{KvRingTooSmall}!u32 {
        if (m_tokens == 0 or per_tok_keys == 0) return m_tokens;
        if (n_ring_slots < per_tok_keys) return error.KvRingTooSmall;
        return @intCast(@min(@as(usize, m_tokens), n_ring_slots / per_tok_keys));
    }

    pub fn estimateSplitForArch(
        mc: *const model_config.ModelConfig,
        rcfg: RunnerConfig,
        spec: arch_spec.ArchSpec,
        backend_kind: hal.BackendKind,
    ) struct { arena_bytes: usize, ring_bytes: usize } {
        const kv_dim: usize = mc.head_dim; // 512
        const idx_dim: usize = mc.indexer_head_dim; // 128
        const win_cap: usize = if (mc.sliding_window_size > 0) mc.sliding_window_size else 128;
        const win_bytes = @as(usize, mc.num_hidden_layers) * win_cap * kv_dim * 2;
        const max_v: usize = mtp_mod.MAX_DRAFT_BLOCK + 1;
        const n_owners: usize = @max(@as(usize, mc.kv_source_layer_ids_len), 1);
        const backup_bytes = @as(usize, mc.num_hidden_layers) * max_v * kv_dim * 2 +
            n_owners * max_v * kv_dim * 2 * 2 + 1024;
        const use_ring = (rcfg.kv_resident_tokens > 0) and (backend_kind != .metal) and (backend_kind != .cpu);
        const use_rkv = (!use_ring) and (backend_kind != .cpu) and
            isMlaRkvSupported(rcfg.kv_mode, @intCast(kv_dim), mc.qk_rope_head_dim) and
            (backend_kind != .metal or (kv_dim == 512 and mc.qk_rope_head_dim == 64));
        const use_kv_i8 = (!use_ring) and (!use_rkv) and rcfg.kv_i8 and (backend_kind != .metal) and ((kv_dim & 31) == 0);
        const main_rb: usize = kvMainRowBytesForMode(@intCast(kv_dim), mc.qk_rope_head_dim, if (use_rkv) rcfg.kv_mode else .fp16, use_kv_i8);
        var comp_bytes: usize = 0;
        for (0..n_owners) |oi| {
            const lid: u32 = @intCast(@max(mc.kv_source_layer_ids[oi], 0));
            const ratio: usize = @max(ds41_cfg.compressRatioAt(mc, lid), 1);
            const cap: usize = (rcfg.max_seq_len + ratio - 1) / ratio + 8;
            if (!use_ring) {
                comp_bytes += cap * main_rb + 256;
            }
            if (use_rkv) {
                comp_bytes += RKV_SINK_ROWS * kv_dim * 2 + 256; // S4 exact FP16 rows 0..3
            }
            comp_bytes += indexProjectionRows(rcfg, cap) * idx_dim * 2 + 4 * kv_dim * 2 + 1024;
            if (backend_kind != .metal) {
                comp_bytes += cap * (idx_dim + 4) + 512; // index_k_i8 + index_k_sc
            }
        }
        var ring_vram: usize = 0;
        if (use_ring) {
            if (mla_kvstream.planFromModelConfig(mc, spec, 2, rcfg.max_seq_len, 8, rcfg.kv_resident_tokens, 1, true, backend_kind)) |pl| {
                ring_vram = @intCast(pl.vram_total_bytes);
            } else |_| {}
        }
        const metal_extra: usize = if (backend_kind == .metal) estimateMetalExtraBytes(mc, rcfg) else 0;
        return .{
            .arena_bytes = win_bytes + backup_bytes + comp_bytes + metal_extra + 1024 * 1024,
            .ring_bytes = ring_vram,
        };
    }

    pub fn estimateBytesForArch(
        mc: *const model_config.ModelConfig,
        rcfg: RunnerConfig,
        spec: arch_spec.ArchSpec,
        backend_kind: hal.BackendKind,
    ) usize {
        const parts = estimateSplitForArch(mc, rcfg, spec, backend_kind);
        return parts.arena_bytes + parts.ring_bytes;
    }

    pub fn estimateArenaBytesForArch(
        mc: *const model_config.ModelConfig,
        rcfg: RunnerConfig,
        spec: arch_spec.ArchSpec,
        backend_kind: hal.BackendKind,
    ) usize {
        return estimateSplitForArch(mc, rcfg, spec, backend_kind).arena_bytes;
    }

    fn estimateMetalExtraBytes(mc: *const model_config.ModelConfig, rcfg: RunnerConfig) usize {
        const kv_dim: usize = mc.head_dim;
        const idx_dim: usize = mc.indexer_head_dim;
        const max_v: usize = mtp_mod.MAX_DRAFT_BLOCK + 1;
        const n_owners: usize = @max(@as(usize, mc.kv_source_layer_ids_len), 1);
        var extra: usize = 0;
        for (0..n_owners) |oi| {
            const lid: u32 = @intCast(@max(mc.kv_source_layer_ids[oi], 0));
            const ratio: usize = @max(ds41_cfg.compressRatioAt(mc, lid), 1);
            const cap: usize = (rcfg.max_seq_len + ratio - 1) / ratio + 8;
            extra += cap * (kv_dim + (kv_dim / 32) * 2 + idx_dim + 2) + 2048;
        }
        const crs_cap: usize = @as(usize, @max(@min(mc.candidate_topk_blocks, 2048), 1)) * @as(usize, @max(mc.candidate_block_size, 1));
        extra += max_v * crs_cap * 4 + max_v * 64 + max_v * 1114112 + 4096;
        return extra;
    }

    pub fn init(device: hal.DeviceHAL, mem_kind: hal.MemKind, mc: *const model_config.ModelConfig, rcfg: RunnerConfig) !KvState {
        return initEx(device, &.{0}, mem_kind, mc, rcfg);
    }

    pub fn initEx(
        device: hal.DeviceHAL,
        dev_indices: []const u32,
        mem_kind: hal.MemKind,
        mc: *const model_config.ModelConfig,
        rcfg: RunnerConfig,
    ) !KvState {
        if (dev_indices.len == 0 or dev_indices.len > abi.HIX2_TP_MAX_WORLD) return error.UnsupportedTpWorld;
        const gfx0 = device.gfxTarget(dev_indices[0]);
        const is_mtl = (gfx0 == hal.METAL_GFX_TARGET);
        const is_metal = is_mtl;
        const is_cpu = (gfx0 == hal.CPU_GFX_TARGET);
        const use_metal_extra = is_mtl and (dev_indices.len == 1);
        const kv_dim: usize = mc.head_dim;
        const idx_dim: usize = mc.indexer_head_dim;
        const win_cap: u32 = if (mc.sliding_window_size > 0) mc.sliding_window_size else 128;
        const max_v: usize = mtp_mod.MAX_DRAFT_BLOCK + 1;
        const n_owners: usize = @min(@as(usize, @max(mc.kv_source_layer_ids_len, 1)), 16);
        const use_ring = (rcfg.kv_resident_tokens > 0) and !is_mtl and !is_cpu;
        const use_rkv = (!use_ring) and !is_cpu and
            isMlaRkvSupported(rcfg.kv_mode, @intCast(kv_dim), mc.qk_rope_head_dim) and
            (!is_mtl or (kv_dim == 512 and mc.qk_rope_head_dim == 64));
        const use_kv_i8 = (!use_ring) and (!use_rkv) and rcfg.kv_i8 and !is_mtl and ((kv_dim & 31) == 0);
        const eff_kv_mode: kv_pager.KvCacheMode = if (use_rkv) rcfg.kv_mode else if (use_kv_i8) .int8_per32 else .fp16;
        const main_rb: u32 = kvMainRowBytesForMode(@intCast(kv_dim), mc.qk_rope_head_dim, if (use_rkv) rcfg.kv_mode else .fp16, use_kv_i8);
        const spec0 = if (is_mtl or is_cpu) arch_spec.specFor(.gfx1030) else arch_spec.specForGfxTarget(gfx0);
        const total = estimateArenaBytesForArch(mc, .{
            .max_seq_len = rcfg.max_seq_len,
            .max_chunk = rcfg.max_chunk,
            .prefill_nax_min_m = rcfg.prefill_nax_min_m,
            .nax_row_chunk = rcfg.nax_row_chunk,
            .allow_no_engram = rcfg.allow_no_engram,
            .kv_resident_tokens = rcfg.kv_resident_tokens,
            .kv_i8 = use_kv_i8,
            .kv_mode = eff_kv_mode,
            .fitq2_index_scratch = rcfg.fitq2_index_scratch,
        }, spec0, if (is_mtl) .metal else if (is_cpu) .cpu else .kfd_aql);
        const crs: u32 = if (use_metal_extra and mc.candidate_topk_blocks > 0 and mc.candidate_topk_blocks <= 2048 and mc.candidate_block_size > 0)
            mc.candidate_topk_blocks * mc.candidate_block_size
        else
            0;

        var out: KvState = .{
            .n_ranks = 0,
            .is_metal = is_metal,
            .arena = undefined,
            .window_va = 0,
            .main_kv_vas = @splat(0),
            .main_kv_i8_vas = @splat(0),
            .main_kv_sc_vas = @splat(0),
            .index_k_vas = @splat(0),
            .index_k_i8_vas = @splat(0),
            .index_k_sc_vas = @splat(0),
            .partial_kv_vas = @splat(0),
            .partial_gate_vas = @splat(0),
            .window_backup_va = 0,
            .verify_comp_kv_va = 0,
            .verify_comp_gate_va = 0,
            .cand_rows_va = 0,
            .cand_len_va = 0,
            .topk_ws_va = 0,
            .cand_row_stride = crs,
            .owner_ratios = @splat(1),
            .n_owners = n_owners,
            .n_layers = mc.num_hidden_layers,
            .kv_stride_elems = @intCast(kv_dim),
            .idx_stride_elems = @intCast(idx_dim),
            .max_seq_len = rcfg.max_seq_len,
            .window_cap = win_cap,
            .max_verify_tokens = @intCast(max_v),
            .main_kv_is_i8 = use_kv_i8,
            .main_kv_is_rkv = use_rkv,
            .kv_mode = eff_kv_mode,
            .main_kv_row_bytes = main_rb,
            .kv_ring_active = use_ring,
        };
        errdefer out.deinit(device);

        for (dev_indices, 0..) |dev_i, ri| {
            var arena = try VramArena.init(device, dev_i, total, mem_kind);
            errdefer arena.deinit(device);

            const win_s = try arena.alloc(@as(usize, mc.num_hidden_layers) * win_cap * kv_dim * 2, 256);
            const win_bk_s = try arena.alloc(@as(usize, mc.num_hidden_layers) * max_v * kv_dim * 2, 256);
            var kv_stream_opt: ?mla_kvstream.MlaKvStream = null;
            errdefer if (kv_stream_opt) |*ks| ks.deinit();
            if (use_ring) {
                const dev_spec = arch_spec.specForGfxTarget(device.gfxTarget(dev_i));
                const live_cus = @max(@as(u32, 1), device.simdCount(dev_i) / @max(dev_spec.simds_per_cu, 1));
                kv_stream_opt = try mla_kvstream.MlaKvStream.initFromModelConfig(
                    std.heap.c_allocator,
                    device,
                    mc,
                    dev_i,
                    live_cus,
                    2,
                    rcfg.max_seq_len,
                    8,
                    rcfg.kv_resident_tokens,
                    1,
                    true,
                    .kfd_aql,
                );
            }
            var main_vas: [16]u64 = @splat(0);
            var main_sink_vas: [16]u64 = @splat(0);
            var main_i8_vas: [16]u64 = @splat(0);
            var main_sc_vas: [16]u64 = @splat(0);
            var idx_vas: [16]u64 = @splat(0);
            var idx_i8_vas: [16]u64 = @splat(0);
            var idx_sc_vas: [16]u64 = @splat(0);
            var pkv_vas: [16]u64 = @splat(0);
            var pg_vas: [16]u64 = @splat(0);
            var owner_ratios: [16]u32 = @splat(1);
            var owner_caps: [16]u32 = @splat(0);
            for (0..n_owners) |oi| {
                const lid: u32 = @intCast(@max(mc.kv_source_layer_ids[oi], 0));
                const ratio: usize = @max(ds41_cfg.compressRatioAt(mc, lid), 1);
                owner_ratios[oi] = @intCast(ratio);
                const cap: usize = (rcfg.max_seq_len + ratio - 1) / ratio + 8;
                owner_caps[oi] = @intCast(cap);
                if (kv_stream_opt) |*ks| {
                    main_vas[oi] = ks.ringOwnerVa(oi);
                } else {
                    main_vas[oi] = (try arena.alloc(cap * main_rb, 256)).va;
                }
                if (use_rkv) {
                    main_sink_vas[oi] = (try arena.alloc(RKV_SINK_ROWS * kv_dim * 2, 256)).va;
                }
                idx_vas[oi] = (try arena.alloc(indexProjectionRows(rcfg, cap) * idx_dim * 2, 256)).va;
                if (!is_mtl) {
                    idx_i8_vas[oi] = (try arena.alloc(cap * idx_dim, 256)).va;
                    idx_sc_vas[oi] = (try arena.alloc(cap * 4, 256)).va;
                }
                pkv_vas[oi] = (try arena.alloc(2 * kv_dim * 2, 256)).va;
                pg_vas[oi] = (try arena.alloc(2 * kv_dim * 2, 256)).va;
                if (use_metal_extra) {
                    main_i8_vas[oi] = (try arena.alloc(cap * kv_dim, 256)).va;
                    main_sc_vas[oi] = (try arena.alloc(cap * (kv_dim / 32) * 2, 256)).va;
                    idx_i8_vas[oi] = (try arena.alloc(cap * idx_dim, 256)).va;
                    idx_sc_vas[oi] = (try arena.alloc(cap * 2, 256)).va;
                }
            }
            const vcomp_kv_s = try arena.alloc(n_owners * max_v * kv_dim * 2, 256);
            const vcomp_g_s = try arena.alloc(n_owners * max_v * kv_dim * 2, 256);
            const cand_rows_va: u64 = if (use_metal_extra and crs > 0) (try arena.alloc(max_v * crs * 4, 256)).va else 0;
            const cand_len_va: u64 = if (use_metal_extra and crs > 0) (try arena.alloc(max_v * 4, 64)).va else 0;
            const topk_ws_va: u64 = if (use_metal_extra) (try arena.alloc(max_v * 1114112, 256)).va else 0;

            out.ranks[ri] = .{
                .arena = arena,
                .window_va = win_s.va,
                .main_kv_vas = main_vas,
                .main_kv_i8_vas = main_i8_vas,
                .main_kv_sc_vas = main_sc_vas,
                .index_k_vas = idx_vas,
                .index_scratch_rows = if (rcfg.fitq2_index_scratch) rcfg.max_chunk + 8 else 0,
                .index_k_i8_vas = idx_i8_vas,
                .index_k_sc_vas = idx_sc_vas,
                .partial_kv_vas = pkv_vas,
                .partial_gate_vas = pg_vas,
                .window_backup_va = win_bk_s.va,
                .verify_comp_kv_va = vcomp_kv_s.va,
                .verify_comp_gate_va = vcomp_g_s.va,
                .cand_rows_va = cand_rows_va,
                .cand_len_va = cand_len_va,
                .topk_ws_va = topk_ws_va,
                .cand_row_stride = crs,
                .owner_ratios = owner_ratios,
                .owner_caps = owner_caps,
                .main_kv_is_i8 = use_kv_i8,
                .main_kv_is_rkv = use_rkv,
                .kv_mode = eff_kv_mode,
                .main_kv_sink_vas = main_sink_vas,
                .main_kv_row_bytes = main_rb,
                .kv_stream = kv_stream_opt,
                .kv_ring_active = use_ring,
            };
            out.n_ranks += 1;
        }
        out.arena = out.ranks[0].arena;
        out.window_va = out.ranks[0].window_va;
        out.main_kv_vas = out.ranks[0].main_kv_vas;
        out.main_kv_sink_vas = out.ranks[0].main_kv_sink_vas;
        out.main_kv_i8_vas = out.ranks[0].main_kv_i8_vas;
        out.main_kv_sc_vas = out.ranks[0].main_kv_sc_vas;
        out.index_k_vas = out.ranks[0].index_k_vas;
        out.index_k_i8_vas = out.ranks[0].index_k_i8_vas;
        out.index_k_sc_vas = out.ranks[0].index_k_sc_vas;
        out.partial_kv_vas = out.ranks[0].partial_kv_vas;
        out.partial_gate_vas = out.ranks[0].partial_gate_vas;
        out.window_backup_va = out.ranks[0].window_backup_va;
        out.verify_comp_kv_va = out.ranks[0].verify_comp_kv_va;
        out.verify_comp_gate_va = out.ranks[0].verify_comp_gate_va;
        out.cand_rows_va = out.ranks[0].cand_rows_va;
        out.cand_len_va = out.ranks[0].cand_len_va;
        out.topk_ws_va = out.ranks[0].topk_ws_va;
        out.owner_ratios = out.ranks[0].owner_ratios;
        return out;
    }

    // Each rank publishes its own partial pair after a rejected draft.
    fn verifyCompRow(self: *const KvState, rank: usize, owner: usize, row: u32) struct { kv: u64, gate: u64 } {
        const offset = (owner * self.max_verify_tokens + row) * self.kv_stride_elems * @sizeOf(f16);
        const local = &self.ranks[rank];
        return .{ .kv = local.verify_comp_kv_va + offset, .gate = local.verify_comp_gate_va + offset };
    }

    pub fn deinit(self: *KvState, device: hal.DeviceHAL) void {
        for (0..self.n_ranks) |ri| {
            if (self.ranks[ri].kv_stream) |*ks| {
                ks.deinit();
                self.ranks[ri].kv_stream = null;
            }
            self.ranks[ri].arena.deinit(device);
        }
        self.n_ranks = 0;
    }
};

const DecodePatch = struct {
    op_idx: u32 = 0,
    ka_off: u32,
    kind: enum {
        rope_pos,
        kv_copy_dst,
        kv_comp_out,
        kv_rmsnorm,
        kv_quant_x,
        kv_quant_i8_row_x,
        kv_quant_i8_dst,
        kv_quant_rkv_dst,
        kv_idx_wk_out,
        kv_i8_blk_wk_out,
        kv_i8_blk_pf_wk_out,
        kv_dense_wk,
        kv_mxfp8_wk,
        kv_mxfp4_wk,
        kv_rope_idx,
        kv_rope_main,
        idx_quant_k_i8,
        kv_idx_quant_i8,
        kv_main_quant_i8,
        idx_score,
        idx_score_i8,
        idx_score_i8_bn64,
        idx_score_i8_compact,
        idx_score_nax,
        idx_score_i8_crows,
        idx_topk,
        idx_topk_radix,
        idx_topk_multi,
        idx_topk_radix_compact,
        sparse_mla_pos,
        sparse_mla_mqa_pos,
        sparse_mla_mqa_ring_pos,
        sparse_mla_mqa_i8_pos,
        sparse_mla_rkv_pos,
        win_store_pos,
    },
    owner: u8 = 0,
    row_delta: u8 = 0,
    ratio: u32 = 1,
    m_tokens: u32 = 1,
    seg_idx: u8 = 0,
};

const RingResolvePatch = struct {
    item_idx: u16,
    owner: u8,
    ratio: u32,
    selected_va: u64,
    selected_k: u32,
    m_tokens: u32,
};

const SteerGraphPatch = struct {
    seg_idx: u8,
    ka_off: u32,
    alphas_off: u32,
    masks_off: u32,
    is_act_prog: bool,
};

const RankDecodeGraph = struct {
    segs: [3]?aql_graph.AqlGraph = .{ null, null, null },
    seg_slot_masks: [3]u32 = .{ 0, 0, 0 },
    seg_count: u8 = 0,
    patches: std.ArrayList(DecodePatch) = std.ArrayList(DecodePatch).empty,
    ring_items: std.ArrayList(RingResolvePatch) = std.ArrayList(RingResolvePatch).empty,
    steer_patches: std.ArrayList(SteerGraphPatch) = std.ArrayList(SteerGraphPatch).empty,

    fn deinit(self: *RankDecodeGraph, allocator: std.mem.Allocator) void {
        for (&self.segs) |*sg| {
            if (sg.*) |*g| g.deinit();
            sg.* = null;
        }
        self.seg_slot_masks = .{ 0, 0, 0 };
        self.seg_count = 0;
        self.patches.deinit(allocator);
        self.patches = std.ArrayList(DecodePatch).empty;
        self.ring_items.deinit(allocator);
        self.ring_items = std.ArrayList(RingResolvePatch).empty;
        self.steer_patches.deinit(allocator);
        self.steer_patches = std.ArrayList(SteerGraphPatch).empty;
    }
};

pub const EngramPrefetchHint = struct {
    slot_window: ?u64 = null,
    tokens: []const u32,
    start_pos: u32,
    ngram_opt: ?*engram_mod.NgramHashState,
};

pub const BatchSlotRef = struct {
    // Physical rows are contiguous per sequence. The first row holds the
    // segment length and subsequent rows hold zero. D0 uses singletons.
    verify_rows: u32 = 1,
    d7_slot: ?u8 = null,
    kv: *KvState,
    start_pos: u32,
    ngram: ?*engram_mod.NgramHashState = null,
};

pub fn validateJointBatch(slots: []const BatchSlotRef) !void {
    if (slots.len < 2 or slots.len > 24) return error.InvalidArgs;
    var i: usize = 0;
    while (i < slots.len) {
        const head = slots[i];
        const width = head.verify_rows;
        if (width < 2 or width > 6 or i + width > slots.len) return error.InvalidArgs;
        for (0..i) |prev| {
            if (slots[prev].kv == head.kv) return error.InvalidArgs;
        }
        for (1..width) |j| {
            const r = slots[i + j];
            if (r.verify_rows != 0 or r.kv != head.kv or r.ngram != head.ngram or r.start_pos != head.start_pos + @as(u32, @intCast(j))) {
                return error.InvalidArgs;
            }
        }
        i += width;
    }
}

const PrefetchEngramState = struct {
    scheduled: bool = false,
    active: bool = false,
    kv_window_va: u64 = 0,
    start_pos: u32 = 0,
    m_tokens: usize = 0,
    first_tok: u32 = 0,
    last_tok: u32 = 0,
    buf_idx: u1 = 0,

    fn matches(self: *const PrefetchEngramState, kv_window_va: u64, start_pos: u32, tokens: []const u32) bool {
        return self.active and self.kv_window_va == kv_window_va and self.start_pos == start_pos and
            self.m_tokens == tokens.len and tokens.len > 0 and
            self.first_tok == tokens[0] and self.last_tok == tokens[tokens.len - 1];
    }
};

const DecodeParityGraph = struct {
    ranks: [abi.HIX2_TP_MAX_WORLD]RankDecodeGraph = @splat(.{}),
    n_ranks: usize = 0,

    fn deinit(self: *DecodeParityGraph, allocator: std.mem.Allocator) void {
        for (0..self.n_ranks) |ri| self.ranks[ri].deinit(allocator);
        self.n_ranks = 0;
    }
};

const KvDecodeGraphSet = struct {
    kv_window_va: u64 = 0,
    parity: [2]DecodeParityGraph = .{ .{}, .{} },

    fn deinit(self: *KvDecodeGraphSet, allocator: std.mem.Allocator) void {
        for (&self.parity) |*p| p.deinit(allocator);
        self.kv_window_va = 0;
    }
};

const KvVerifyGraphSet = struct {
    kv_window_va: u64 = 0,
    by_m: [mtp_mod.MAX_DRAFT_BLOCK + 2][2]DecodeParityGraph = @splat(.{ .{}, .{} }),

    fn deinit(self: *KvVerifyGraphSet, allocator: std.mem.Allocator) void {
        for (&self.by_m) |*pair| {
            for (pair) |*p| p.deinit(allocator);
        }
        self.kv_window_va = 0;
    }
};

const Ds41GateNormArgs = extern struct {
    gates: abi.Hix2Ds41MhcGatesSplitArgs,
    norm: abi.Hix2Ds41RmsNormArgs,

    comptime {
        std.debug.assert(@sizeOf(Ds41GateNormArgs) == 136);
    }
};

pub const Ds41Kernels = struct {
    // Common DeepSeek-V4.1 kernels (identical symbols on Metal & RDNA)
    embed_gather: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
    mhc_gates: hal.KernelDesc,
    mhc_gates_p1: hal.KernelDesc,
    mhc_gates_p1_m4: ?hal.KernelDesc = null,
    mhc_gates_p1_m8: ?hal.KernelDesc = null,
    mhc_gates_p1_gemm: ?hal.KernelDesc = null,
    mhc_gates_p1_pre_mix: ?hal.KernelDesc = null,
    gate_norm: ?hal.KernelDesc = null,
    mhc_gates_p2: hal.KernelDesc,
    mhc_pre_mix: hal.KernelDesc,
    mhc_combine: hal.KernelDesc,
    mhc_collapse: hal.KernelDesc,
    mhc_combine_collapse: ?hal.KernelDesc = null,
    rope_partial: hal.KernelDesc,
    kv_window_store: hal.KernelDesc,
    compress_pool: hal.KernelDesc,
    indexer_score: hal.KernelDesc,
    indexer_score_b8: hal.KernelDesc,
    indexer_score_bm32: ?hal.KernelDesc = null,
    indexer_quant_i8: ?hal.KernelDesc = null,
    indexer_score_i8_bm64: ?hal.KernelDesc = null,
    indexer_score_i8_narrow: ?hal.KernelDesc = null,
    indexer_score_i8_bm32_bn64_h4: ?hal.KernelDesc = null,
    indexer_score_i8_compact: ?hal.KernelDesc = null,
    indexer_topk: hal.KernelDesc,
    indexer_topk_radix: ?hal.KernelDesc = null,
    kv_quant_i8_g32: ?hal.KernelDesc = null,
    kv_quant_rkv: ?hal.KernelDesc = null,
    kv_quant_rkv_8b: ?hal.KernelDesc = null,
    kv_quant_fp8_e4m3: ?hal.KernelDesc = null,
    kv_quant_fp8_e5m2: ?hal.KernelDesc = null,
    sparse_mla: hal.KernelDesc,
    sparse_mla_mqa8: ?hal.KernelDesc = null,
    sparse_mla_mqa8_splitk: ?hal.KernelDesc = null,
    sparse_mla_mqa8_splitk_i8: ?hal.KernelDesc = null,
    sparse_mla_mqa8_splitk_ring: ?hal.KernelDesc = null,
    sparse_mla_mqa8_splitk_i8_ring: ?hal.KernelDesc = null,
    sparse_mla_rkv_8b: ?hal.KernelDesc = null,
    sparse_mla_rkv_8b_gen: ?hal.KernelDesc = null,
    sparse_mla_rkv_8b_pf_sdot4: ?hal.KernelDesc = null,
    sparse_mla_rkv_6b: ?hal.KernelDesc = null,
    sparse_mla_rkv_5b: ?hal.KernelDesc = null,
    sparse_mla_rkv_4b: ?hal.KernelDesc = null,
    sparse_mla_rkv_hi4: ?hal.KernelDesc = null,
    sparse_mla_rkv_fp8_e4m3: ?hal.KernelDesc = null,
    sparse_mla_rkv_fp8_e5m2: ?hal.KernelDesc = null,
    sparse_mla_mqa8_splitk_premat: ?hal.KernelDesc = null,
    sparse_mla_mqa8_splitk_i8_premat: ?hal.KernelDesc = null,
    materialize_selected_kv_f16: ?hal.KernelDesc = null,
    materialize_selected_kv_i8: ?hal.KernelDesc = null,
    sparse_mla_splitk_reduce: ?hal.KernelDesc = null,
    mla_kv_resolve_meta: ?hal.KernelDesc = null,
    mla_kv_copy_misses: ?hal.KernelDesc = null,
    mega_decode_k: ?hal.KernelDesc = null,
    mega_decode_tp_k: ?hal.KernelDesc = null,
    mega_slice_tp_k: ?hal.KernelDesc = null,
    mega_verify_m6_tp_k: ?hal.KernelDesc = null,
    mega_verify_m8_tp_k: ?hal.KernelDesc = null,
    mega_verify_slice_m6_tp_k: ?hal.KernelDesc = null,
    mega_verify_slice_m8_tp_k: ?hal.KernelDesc = null,
    copy_rows: hal.KernelDesc,
    strided_copy_2d: hal.KernelDesc,
    router: hal.KernelDesc,
    router_p1: hal.KernelDesc,
    router_p2: hal.KernelDesc,
    router_gemm_bf16: ?hal.KernelDesc = null,
    router_gemm_i8: ?hal.KernelDesc = null,
    router_quant_x_i8: ?hal.KernelDesc = null,
    clamped_swiglu: hal.KernelDesc,
    moe_accum: hal.KernelDesc,
    moe_accum_vec8: ?hal.KernelDesc = null,
    moe_accum_vec8_p2p_stage: ?hal.KernelDesc = null,
    dense_bf16_gemv: hal.KernelDesc,
    dense_bf16_gemm: ?hal.KernelDesc = null,
    dense_gemm: ?dense_gemm_mod.Kernels = null,
    argmax_f32: hal.KernelDesc,
    argmax_pair_f32: ?hal.KernelDesc = null,
    moe_bucket: hal.KernelDesc,
    ds41_ep_filter_routes: ?hal.KernelDesc = null,
    ds41_rmsnorm_fwht_i8: ?hal.KernelDesc = null,
    ds41_rmsnorm_fwht_router_i8: ?hal.KernelDesc = null,
    ds41_clamped_swiglu_fwht_i8: ?hal.KernelDesc = null,
    ds41_clamped_swiglu_fwht_i8_w32: ?hal.KernelDesc = null,
    ds41_clamped_swiglu_fwht_i8_cta: ?hal.KernelDesc = null,
    ds41_fwht_quant_i8_strided: ?hal.KernelDesc = null,
    w4a4_pack_act: ?hal.KernelDesc = null,
    w4a4_pack_w_i8: ?hal.KernelDesc = null,
    w4a4_pack_w_mxfp4: ?hal.KernelDesc = null,
    w4a4_gemm_64x128: ?hal.KernelDesc = null,

    // Metal HI2 v6 kernels (loaded only on Metal)
    metal: ?test_ops.MetalKernels = null,

    // RDNA HI2 v6 kernels
    v5_fwht_quant: ?hal.KernelDesc = null,
    v5_fwht_quant_multirow: ?hal.KernelDesc = null,
    v6_gemv_a8: ?hal.KernelDesc = null,
    v6_gemv_a8_cta_sk4: ?hal.KernelDesc = null,
    v6_gemv_a8_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_m6: ?hal.KernelDesc = null,
    v6_gemv_a8_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_grouped: ?hal.KernelDesc = null,
    v6_gemv_a8_cid18_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_cid18_soa_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_cid2_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_cid2_soa_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_cid5_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_cid5_soa_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_cid6_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_cid6_soa_m8: ?hal.KernelDesc = null,
    v6_gemv_a8_cid6_soa_grouped: ?hal.KernelDesc = null,
    v6_gemv_a8_soa_fast_grouped: ?hal.KernelDesc = null,
    v6_wo_a_soa_m6: ?hal.KernelDesc = null,
    v6_gemv_a8_plain8_soa_m4: ?hal.KernelDesc = null,
    v6_gemv_a8_plain8_soa_m8: ?hal.KernelDesc = null,
    v6_gemm_a8_bm16: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64: ?hal.KernelDesc = null,
    v6_gemm_a8_bm32_bn128_plain8: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_plain8: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_cid18: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_cid2: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_cid5: ?hal.KernelDesc = null,
    v6_gemm_a8_bm64_bn128_soa: ?hal.KernelDesc = null,
    v6_gemm_a8_bm32_bn128_soa: ?hal.KernelDesc = null,
    v6_decode_i8_soa_coop: ?hal.KernelDesc = null,
    v6_decode_i8_nosoa: ?hal.KernelDesc = null,
    v6_pf_dot4_64x128x64: ?hal.KernelDesc = null,
    v6_pf_dot4_64x128x64_blk: ?hal.KernelDesc = null,
    v6_pf_dot4_64x128x64_plain8: ?hal.KernelDesc = null,
    v6_pf_dot4_32x128x64: ?hal.KernelDesc = null,
    v6_pf_dot4_32x128x64_blk: ?hal.KernelDesc = null,
    v6_pf_dot4_32x128x64_soa: ?hal.KernelDesc = null,
    v6_pf_dot4_32x128x64_soa_fast: ?hal.KernelDesc = null,
    v6_pf_dot4_32x128x64_soa_fast_dual: ?hal.KernelDesc = null,
    v6_pf_dot4_64x128x64_soa_fast: ?hal.KernelDesc = null,
    v6_pf_dot4_32x128x64_cid2: ?hal.KernelDesc = null,
    v6_pf_dot4_32x128x64_cid5: ?hal.KernelDesc = null,
    v6_pf_dot4_32x128x64_cid6: ?hal.KernelDesc = null,
    v6_pf_dot4_32x128x64_cid17: ?hal.KernelDesc = null,
    qwen4_moe_sort_tiles_1cta: ?hal.KernelDesc = null,
    qwen4_moe_group_small_m: ?hal.KernelDesc = null,

    // RDNA MXFP4 / MXFP8 kernels
    mxfp4_gemv_f16: ?hal.KernelDesc = null,
    mxfp4_gemm_f16: ?hal.KernelDesc = null,
    mxfp4_gemm_64x128_f16: ?hal.KernelDesc = null,
    mxfp4_moe_gemv_f16: ?hal.KernelDesc = null,
    mxfp4_moe_gemm_f16: ?hal.KernelDesc = null,
    mxfp4_moe_gemm_16x128_f16: ?hal.KernelDesc = null,
    mxfp4_moe_gemm_32x128_f16: ?hal.KernelDesc = null,
    mxfp8_w8a16_gemv: ?hal.KernelDesc = null,
    mxfp8_w8a16_gemm: ?hal.KernelDesc = null,
    mxfp8_w8a16_gemm_64x128: ?hal.KernelDesc = null,
    mxfp8_moe_w8a16_gemv: ?hal.KernelDesc = null,
    mxfp8_moe_w8a16_gemm: ?hal.KernelDesc = null,
    mxfp8_moe_w8a16_gemm_16x128: ?hal.KernelDesc = null,
    mxfp8_moe_w8a16_gemm_32x128: ?hal.KernelDesc = null,
    mxfp_moe_sort_1cta: ?hal.KernelDesc = null,

    // TrellisMX kernels (RDNA + Metal)
    trellis_input_boundary_i8: ?hal.KernelDesc = null,
    trellis_inter_boundary_i8: ?hal.KernelDesc = null,
    trellis_output_accum: ?hal.KernelDesc = null,
    trellis_gemv_grouped: ?hal.KernelDesc = null,
    trellis_gemv_grouped_i8: ?hal.KernelDesc = null,
    trellis_gemv_grouped_k4: ?hal.KernelDesc = null,
    trellis_moe_gemm: ?hal.KernelDesc = null,
    trellis_moe_gemm_i8: ?hal.KernelDesc = null,
    trellis_moe_gemm_k4: ?hal.KernelDesc = null,
    trellis_quant_i8_row: ?hal.KernelDesc = null,
    trellis_i8_blk64_gemv: ?hal.KernelDesc = null,
    trellis_rmsnorm_quant_i8_row: ?hal.KernelDesc = null,
    trellis_clamped_swiglu_quant_i8_row: ?hal.KernelDesc = null,
    trellis_decode_i8_csf: ?hal.KernelDesc = null,
    trellis_gemv_bucketed: ?hal.KernelDesc = null,
    trellis_gemv_fast: ?hal.KernelDesc = null,
    trellis_gemv_2rt_loop: ?hal.KernelDesc = null,
    trellis_moe_nax_bm16_bn64: ?hal.KernelDesc = null,
    trellis_moe_nax_bm64_bn128: ?hal.KernelDesc = null,
    trellis_moe_nax_bm64_bk128: ?hal.KernelDesc = null,
    trellis_moe_nax_bm64_bk128_chunked: ?hal.KernelDesc = null,

    fn initOptionalDefaults(out: *Ds41Kernels) void {
        const info = @typeInfo(Ds41Kernels).@"struct";
        inline for (info.field_names, info.field_types) |fname, FType| {
            if (@typeInfo(FType) == .optional) @field(out.*, fname) = null;
        }
    }

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        hsaco_dir: []const u8,
        is_metal: bool,
        qmode: weights_mod.QuantMode,
        grouped_prefill: bool,
        greedy_order: bool,
    ) !Ds41Kernels {
        const mhc_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_mhc.hsaco");
        const mla_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_sparse_mla.hsaco");
        const moe_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_moe.hsaco");

        var out: Ds41Kernels = undefined;
        initOptionalDefaults(&out);

        try kernel_bundle.loadRequiredInto(&out, device, mhc_mod, .{
            .embed_gather = "hix2_ds41_embed_gather",
            .rmsnorm = "hix2_ds41_rmsnorm",
            .mhc_gates = "hix2_ds41_mhc_gates",
            .mhc_gates_p1 = "hix2_ds41_mhc_gates_p1",
            .mhc_gates_p2 = "hix2_ds41_mhc_gates_p2",
            .mhc_pre_mix = "hix2_ds41_mhc_pre_mix",
            .mhc_combine = "hix2_ds41_mhc_combine",
            .mhc_collapse = "hix2_ds41_mhc_collapse",
        });
        if (greedy_order) out.rmsnorm = try device.getKernel(mhc_mod, "hix2_ds41_rmsnorm_ordered");
        try kernel_bundle.loadRequiredInto(&out, device, mla_mod, .{
            .rope_partial = "hix2_ds41_rope_partial",
            .kv_window_store = "hix2_ds41_kv_window_store",
            .compress_pool = "hix2_ds41_compress_pool",
            .indexer_score = "hix2_ds41_indexer_score",
            .indexer_score_b8 = "hix2_ds41_indexer_score_b8",
            .indexer_topk = "hix2_ds41_indexer_topk",
            .sparse_mla = "hix2_ds41_sparse_mla",
            .copy_rows = "hix2_ds41_copy_rows",
            .strided_copy_2d = "hix2_ds41_strided_copy_2d",
        });
        try kernel_bundle.loadRequiredInto(&out, device, moe_mod, .{
            .router = "hix2_ds41_router",
            .router_p1 = "hix2_ds41_router_p1",
            .router_p2 = "hix2_ds41_router_p2",
            .clamped_swiglu = "hix2_ds41_clamped_swiglu",
            .moe_accum = "hix2_ds41_moe_accum",
            .dense_bf16_gemv = "hix2_ds41_dense_bf16_gemv",
            .argmax_f32 = "hix2_ds41_argmax_f32",
            .moe_bucket = "hix2_ds41_moe_bucket",
        });
        try kernel_bundle.loadOptionalInto(&out, device, moe_mod, .{
            .dense_bf16_gemm = "hix2_ds41_dense_bf16_gemm",
            .moe_accum_vec8 = "hix2_ds41_moe_accum_vec8",
        }, .allow_missing);

        if (!is_metal) {
            try kernel_bundle.loadOptionalInto(&out, device, mhc_mod, .{
                .mhc_gates_p1_m4 = "hix2_ds41_mhc_gates_p1_m4",
                .mhc_gates_p1_m8 = "hix2_ds41_mhc_gates_p1_m8",
                .mhc_gates_p1_gemm = "hix2_ds41_mhc_gates_p1_gemm",
                .mhc_gates_p1_pre_mix = "hix2_ds41_mhc_gates_p1_pre_mix",
                .gate_norm = "hix2_ds41_gate_norm",
                .mhc_combine_collapse = "hix2_ds41_mhc_combine_collapse",
            }, .allow_missing);
            try kernel_bundle.loadOptionalInto(&out, device, mla_mod, .{
                .indexer_score_bm32 = "hix2_ds41_indexer_score_bm32",
                .indexer_quant_i8 = "hix2_ds41_indexer_quant_i8",
                .indexer_score_i8_bm64 = "hix2_ds41_indexer_score_i8_bm64",
                .indexer_score_i8_narrow = "hix2_ds41_indexer_score_i8_narrow",
                .indexer_score_i8_bm32_bn64_h4 = "hix2_ds41_indexer_score_i8_bm32_bn64_h4",
                .indexer_score_i8_compact = "hix2_ds41_indexer_score_i8_compact",
                .indexer_topk_radix = "hix2_ds41_indexer_topk_radix",
                .kv_quant_i8_g32 = "hix2_ds41_kv_quant_i8_g32",
                .sparse_mla_mqa8 = "hix2_ds41_sparse_mla_mqa8",
                .sparse_mla_mqa8_splitk = "hix2_ds41_sparse_mla_mqa8_splitk",
                .sparse_mla_mqa8_splitk_i8 = "hix2_ds41_sparse_mla_mqa8_splitk_i8",
                .sparse_mla_mqa8_splitk_ring = "hix2_ds41_sparse_mla_mqa8_splitk_ring",
                .sparse_mla_mqa8_splitk_i8_ring = "hix2_ds41_sparse_mla_mqa8_splitk_i8_ring",
                .sparse_mla_mqa8_splitk_premat = "hix2_ds41_sparse_mla_mqa8_splitk_premat",
                .sparse_mla_mqa8_splitk_i8_premat = "hix2_ds41_sparse_mla_mqa8_splitk_i8_premat",
                .materialize_selected_kv_f16 = "hix2_ds41_materialize_selected_kv_f16",
                .materialize_selected_kv_i8 = "hix2_ds41_materialize_selected_kv_i8",
                .sparse_mla_splitk_reduce = "hix2_ds41_sparse_mla_splitk_reduce",
            }, .allow_missing);
            try kernel_bundle.loadOptionalInto(&out, device, moe_mod, .{
                .router_gemm_bf16 = "hix2_ds41_router_gemm_bf16",
                .router_gemm_i8 = "hix2_ds41_router_gemm_i8",
                .router_quant_x_i8 = "hix2_ds41_router_quant_x_i8",
                .moe_accum_vec8_p2p_stage = "hix2_ds41_moe_accum_vec8_p2p_stage",
                .argmax_pair_f32 = "hix2_ds41_argmax_pair_f32",
                .ds41_ep_filter_routes = "hix2_ds41_ep_filter_routes",
                .ds41_rmsnorm_fwht_i8 = "hix2_ds41_rmsnorm_fwht_i8",
                .ds41_rmsnorm_fwht_router_i8 = "hix2_ds41_rmsnorm_fwht_router_i8",
                .ds41_clamped_swiglu_fwht_i8 = "hix2_ds41_clamped_swiglu_fwht_i8",
                .ds41_clamped_swiglu_fwht_i8_w32 = "hix2_ds41_clamped_swiglu_fwht_i8_w32",
                .ds41_clamped_swiglu_fwht_i8_cta = "hix2_ds41_clamped_swiglu_fwht_i8_cta",
                .ds41_fwht_quant_i8_strided = "hix2_ds41_fwht_quant_i8_strided",
            }, .allow_missing);
        }

        if (is_metal) {
            try kernel_bundle.loadOptionalInto(&out, device, mla_mod, .{
                .sparse_mla_splitk_reduce = "hix2_ds41_sparse_mla_splitk_reduce",
                .kv_quant_rkv = "hix2_ds41_kv_quant_rkv",
                .kv_quant_fp8_e4m3 = "hix2_ds41_kv_quant_fp8_e4m3",
                .kv_quant_fp8_e5m2 = "hix2_ds41_kv_quant_fp8_e5m2",
                .sparse_mla_rkv_8b = "hix2_ds41_sparse_mla_rkv_8b",
                .sparse_mla_rkv_8b_gen = "hix2_ds41_sparse_mla_rkv_8b_gen",
                .sparse_mla_rkv_8b_pf_sdot4 = "hix2_ds41_sparse_mla_rkv_8b_pf_sdot4",
                .sparse_mla_rkv_6b = "hix2_ds41_sparse_mla_rkv_6b",
                .sparse_mla_rkv_5b = "hix2_ds41_sparse_mla_rkv_5b",
                .sparse_mla_rkv_4b = "hix2_ds41_sparse_mla_rkv_4b",
                .sparse_mla_rkv_hi4 = "hix2_ds41_sparse_mla_rkv_hi4",
                .sparse_mla_rkv_fp8_e4m3 = "hix2_ds41_sparse_mla_rkv_fp8_e4m3",
                .sparse_mla_rkv_fp8_e5m2 = "hix2_ds41_sparse_mla_rkv_fp8_e5m2",
            }, .allow_missing);
            out.metal = try test_ops.MetalKernels.load(allocator, io, device, hsaco_dir);
            if (qmode == .trellismx) {
                const tm_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_trellismx.hsaco");
                const MetalTrellisReq = struct {
                    trellis_input_boundary_i8: hal.KernelDesc,
                    trellis_inter_boundary_i8: hal.KernelDesc,
                    trellis_output_accum: hal.KernelDesc,
                    trellis_quant_i8_row: hal.KernelDesc,
                    trellis_decode_i8_csf: hal.KernelDesc,
                    trellis_gemv_bucketed: hal.KernelDesc,
                    trellis_gemv_fast: hal.KernelDesc,
                    trellis_moe_nax_bm16_bn64: hal.KernelDesc,
                    trellis_moe_nax_bm64_bn128: hal.KernelDesc,
                    trellis_moe_nax_bm64_bk128: hal.KernelDesc,
                    trellis_moe_nax_bm64_bk128_chunked: hal.KernelDesc,
                };
                const tm = try kernel_bundle.loadRequired(MetalTrellisReq, device, tm_mod, .{
                    .trellis_input_boundary_i8 = "hix2_ds41_trellismx_input_boundary_i8",
                    .trellis_inter_boundary_i8 = "hix2_ds41_trellismx_inter_boundary_i8",
                    .trellis_output_accum = "hix2_ds41_trellismx_output_accum",
                    .trellis_quant_i8_row = "hix2_ds41_quant_i8_row",
                    .trellis_decode_i8_csf = "hix2_ds41_trellismx_decode_i8_csf",
                    .trellis_gemv_bucketed = "hix2_ds41_trellismx_gemv_grouped",
                    .trellis_gemv_fast = "hix2_ds41_trellismx_gemv_2rt_m4",
                    .trellis_moe_nax_bm16_bn64 = "hix2_ds41_trellismx_moe_nax_bm16_bn64",
                    .trellis_moe_nax_bm64_bn128 = "hix2_ds41_trellismx_moe_nax_bm64_bn128",
                    .trellis_moe_nax_bm64_bk128 = "hix2_ds41_trellismx_moe_nax_bm64_bk128",
                    .trellis_moe_nax_bm64_bk128_chunked = "hix2_ds41_trellismx_moe_nax_bm64_bk128_u32_chunked",
                });
                inline for (@typeInfo(MetalTrellisReq).@"struct".field_names) |fname| {
                    @field(out, fname) = @field(tm, fname);
                }
                // Intentionally aliases `hix2_ds41_trellismx_gemv_2rt_m4`.
                out.trellis_gemv_2rt_loop = tm.trellis_gemv_fast;
            }
            return out;
        }
        if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "w4a4_prefill.hsaco")) |w4_mod| {
            try kernel_bundle.loadOptionalInto(&out, device, w4_mod, .{
                .w4a4_pack_act = "hix2_w4a4_pack_act_i8_to_i4",
                .w4a4_pack_w_i8 = "hix2_w4a4_pack_w_i8_to_i4",
                .w4a4_pack_w_mxfp4 = "hix2_w4a4_pack_w_mxfp4_to_i4",
                .w4a4_gemm_64x128 = "hix2_w4a4_gemm_64x128",
            }, .allow_missing);
        } else |_| {}
        if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_mla_kvstream.hsaco")) |kvs_mod| {
            try kernel_bundle.loadOptionalInto(&out, device, kvs_mod, .{
                .mla_kv_resolve_meta = "hix2_ds41_mla_kv_resolve_meta",
                .mla_kv_copy_misses = "hix2_ds41_mla_kv_copy_misses",
            }, .allow_missing);
        } else |_| {}
        if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_rkv_mla.hsaco")) |rkv_mod| {
            try kernel_bundle.loadOptionalInto(&out, device, rkv_mod, .{
                .kv_quant_rkv = "hix2_ds41_kv_quant_rkv",
                .kv_quant_rkv_8b = "hix2_ds41_kv_quant_rkv_8b",
                .kv_quant_fp8_e4m3 = "hix2_ds41_kv_quant_fp8_e4m3",
                .kv_quant_fp8_e5m2 = "hix2_ds41_kv_quant_fp8_e5m2",
                .sparse_mla_rkv_8b = "hix2_ds41_sparse_mla_rkv_8b",
                .sparse_mla_rkv_8b_gen = "hix2_ds41_sparse_mla_rkv_8b_gen",
                .sparse_mla_rkv_8b_pf_sdot4 = "hix2_ds41_sparse_mla_rkv_8b_pf_sdot4",
                .sparse_mla_rkv_6b = "hix2_ds41_sparse_mla_rkv_6b",
                .sparse_mla_rkv_5b = "hix2_ds41_sparse_mla_rkv_5b",
                .sparse_mla_rkv_4b = "hix2_ds41_sparse_mla_rkv_4b",
                .sparse_mla_rkv_hi4 = "hix2_ds41_sparse_mla_rkv_hi4",
                .sparse_mla_rkv_fp8_e4m3 = "hix2_ds41_sparse_mla_rkv_fp8_e4m3",
                .sparse_mla_rkv_fp8_e5m2 = "hix2_ds41_sparse_mla_rkv_fp8_e5m2",
            }, .allow_missing);
        } else |_| {}
        if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_megakernel.hsaco")) |mega_mod| {
            try kernel_bundle.loadOptionalInto(&out, device, mega_mod, .{
                .mega_decode_k = "hix2_dsv41_decode_megakernel_v6",
                .mega_decode_tp_k = "hix2_dsv41_decode_megakernel_v6_tp",
                .mega_slice_tp_k = "hix2_dsv41_decode_slice_v6_tp",
                .mega_verify_m6_tp_k = "hix2_dsv41_verify_megakernel_v6_tp_m6",
                .mega_verify_m8_tp_k = "hix2_dsv41_verify_megakernel_v6_tp_m8",
                .mega_verify_slice_m6_tp_k = "hix2_dsv41_verify_slice_v6_tp_m6",
                .mega_verify_slice_m8_tp_k = "hix2_dsv41_verify_slice_v6_tp_m8",
            }, .allow_missing);
        } else |_| {}

        if (qmode == .fitq2) {
            const grouped_verify = fitq2_experts.groupedVerifyEnabled();
            if (grouped_prefill or grouped_verify) {
                const module = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_moe.hsaco");
                if (grouped_prefill) out.qwen4_moe_sort_tiles_1cta = try device.getKernel(module, "hix2_qwen4_moe_sort_tiles_1cta");
                if (grouped_verify) out.qwen4_moe_group_small_m = try device.getKernel(module, "hix2_qwen4_moe_group_small_m");
            }
        }

        if (qmode == .hi2_v6 or qmode == .trellismx) {
            const v6_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v6.hsaco");
            const qmoe_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_moe.hsaco");
            try kernel_bundle.loadOptionalInto(&out, device, v6_mod, .{
                .v6_pf_dot4_64x128x64_blk = "hix2_v6_pf_dot4_64x128x64_blk",
                .v6_pf_dot4_64x128x64_plain8 = "hix2_v6_pf_dot4_64x128x64_plain8",
                .v6_pf_dot4_32x128x64 = "hix2_v6_pf_dot4_32x128x64",
                .v6_pf_dot4_32x128x64_blk = "hix2_v6_pf_dot4_32x128x64_blk",
                .v6_pf_dot4_32x128x64_soa = "hix2_v6_pf_dot4_32x128x64_soa",
                .v6_pf_dot4_32x128x64_soa_fast = "hix2_v6_pf_dot4_32x128x64_soa_fast",
                .v6_pf_dot4_32x128x64_soa_fast_dual = "hix2_v6_pf_dot4_32x128x64_soa_fast_dual",
                .v6_pf_dot4_64x128x64_soa_fast = "hix2_v6_pf_dot4_64x128x64_soa_fast",
                .v6_pf_dot4_32x128x64_cid2 = "hix2_v6_pf_dot4_32x128x64_cid2",
                .v6_pf_dot4_32x128x64_cid5 = "hix2_v6_pf_dot4_32x128x64_cid5",
                .v6_pf_dot4_32x128x64_cid6 = "hix2_v6_pf_dot4_32x128x64_cid6",
                .v6_pf_dot4_32x128x64_cid17 = "hix2_v6_pf_dot4_32x128x64_cid17",
            }, .allow_missing);
            try kernel_bundle.loadOptionalInto(&out, device, qmoe_mod, .{
                .qwen4_moe_sort_tiles_1cta = "hix2_qwen4_moe_sort_tiles_1cta",
                .qwen4_moe_group_small_m = "hix2_qwen4_moe_group_small_m",
            }, .require_on_rocm);
            if (qmode == .hi2_v6) {
                const v5_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v5.hsaco");
                try kernel_bundle.loadOptionalInto(&out, device, v5_mod, .{
                    .v5_fwht_quant = "hix2_v5_fwht_quant_i8",
                    .v5_fwht_quant_multirow = "hix2_v5_fwht_quant_i8_multirow",
                }, .require_on_rocm);
                try kernel_bundle.loadOptionalInto(&out, device, v6_mod, .{
                    .v6_gemv_a8 = "hix2_v6_gemv_a8",
                    .v6_gemv_a8_cta_sk4 = "hix2_v6_gemv_a8_cta_sk4",
                    .v6_gemv_a8_m4 = "hix2_v6_gemv_a8_m4",
                    .v6_gemv_a8_m6 = "hix2_v6_gemv_a8_m6",
                    .v6_gemv_a8_m8 = "hix2_v6_gemv_a8_m8",
                    .v6_gemv_a8_grouped = "hix2_v6_gemv_a8_grouped",
                    .v6_gemv_a8_cid18_soa_m4 = "hix2_v6_gemv_a8_cid18_soa_m4",
                    .v6_gemv_a8_cid18_soa_m8 = "hix2_v6_gemv_a8_cid18_soa_m8",
                    .v6_gemv_a8_cid2_soa_m4 = "hix2_v6_gemv_a8_cid2_soa_m4",
                    .v6_gemv_a8_cid2_soa_m8 = "hix2_v6_gemv_a8_cid2_soa_m8",
                    .v6_gemv_a8_cid5_soa_m4 = "hix2_v6_gemv_a8_cid5_soa_m4",
                    .v6_gemv_a8_cid5_soa_m8 = "hix2_v6_gemv_a8_cid5_soa_m8",
                    .v6_gemv_a8_plain8_soa_m4 = "hix2_v6_gemv_a8_plain8_soa_m4",
                    .v6_gemv_a8_plain8_soa_m8 = "hix2_v6_gemv_a8_plain8_soa_m8",
                    .v6_gemm_a8_bm16 = "hix2_v6_gemm_a8_bm16",
                    .v6_gemm_a8_bm64 = "hix2_v6_gemm_a8_bm64",
                    .v6_gemm_a8_bm32_bn128_plain8 = "hix2_v6_gemm_a8_bm32_bn128_plain8",
                    .v6_gemm_a8_bm64_bn128_plain8 = "hix2_v6_gemm_a8_bm64_bn128_plain8",
                    .v6_gemm_a8_bm64_bn128_cid18 = "hix2_v6_gemm_a8_bm64_bn128_cid18",
                    .v6_gemm_a8_bm64_bn128_cid2 = "hix2_v6_gemm_a8_bm64_bn128_cid2",
                    .v6_gemm_a8_bm64_bn128_cid5 = "hix2_v6_gemm_a8_bm64_bn128_cid5",
                }, .require_on_rocm);
                try kernel_bundle.loadOptionalInto(&out, device, v6_mod, .{
                    .v6_gemv_a8_cid6_soa_m4 = "hix2_v6_gemv_a8_cid6_soa_m4",
                    .v6_gemv_a8_cid6_soa_m8 = "hix2_v6_gemv_a8_cid6_soa_m8",
                    .v6_gemv_a8_cid6_soa_grouped = "hix2_v6_gemv_a8_cid6_soa_grouped",
                    .v6_gemv_a8_soa_fast_grouped = "hix2_v6_gemv_a8_soa_fast_grouped",
                    .v6_wo_a_soa_m6 = "hix2_v6_wo_a_soa_m6",
                    .v6_gemm_a8_bm64_bn128_soa = "hix2_v6_gemm_a8_bm64_bn128_soa",
                    .v6_gemm_a8_bm32_bn128_soa = "hix2_v6_gemm_a8_bm32_bn128_soa",
                    .v6_decode_i8_soa_coop = "hix2_v6_decode_to_i8_soa_coop",
                    .v6_decode_i8_nosoa = "hix2_v6_decode_to_i8_nosoa",
                    .v6_pf_dot4_64x128x64 = "hix2_v6_pf_dot4_64x128x64",
                }, .allow_missing);
            } else {
                const tm_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dsv41_trellismx.hsaco");
                try kernel_bundle.loadOptionalInto(&out, device, tm_mod, .{
                    .trellis_input_boundary_i8 = "hix2_ds41_trellismx_input_boundary_i8",
                    .trellis_inter_boundary_i8 = "hix2_ds41_trellismx_inter_boundary_i8",
                    .trellis_output_accum = "hix2_ds41_trellismx_output_accum",
                    .trellis_gemv_grouped = "hix2_ds41_trellismx_gemv_grouped",
                    .trellis_moe_gemm = "hix2_ds41_trellismx_moe_gemm",
                    .trellis_quant_i8_row = "hix2_ds41_quant_i8_row",
                    .trellis_i8_blk64_gemv = "hix2_ds41_i8_blk64_gemv",
                }, .require_on_rocm);
                try kernel_bundle.loadOptionalInto(&out, device, tm_mod, .{
                    .trellis_gemv_grouped_i8 = "hix2_ds41_trellismx_gemv_grouped_i8",
                    .trellis_gemv_grouped_k4 = "hix2_ds41_trellismx_gemv_grouped_k4",
                    .trellis_moe_gemm_i8 = "hix2_ds41_trellismx_moe_gemm_i8",
                    .trellis_moe_gemm_k4 = "hix2_ds41_trellismx_moe_gemm_k4",
                    .trellis_rmsnorm_quant_i8_row = "hix2_ds41_rmsnorm_quant_i8_row",
                    .trellis_clamped_swiglu_quant_i8_row = "hix2_ds41_clamped_swiglu_quant_i8_row",
                }, .allow_missing);
                if (device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dense_gemm.hsaco")) |dm| {
                    out.dense_gemm = dense_gemm_mod.Kernels.load(device, dm) catch null;
                } else |_| {}
            }
        } else {
            const mxfp_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "mxfp_gemm.hsaco");
            const m5_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "mistral5_ops.hsaco");
            try kernel_bundle.loadOptionalInto(&out, device, mxfp_mod, .{
                .mxfp4_gemv_f16 = "hix2_mxfp4_gemv_f16",
                .mxfp4_gemm_f16 = "hix2_mxfp4_gemm_f16",
                .mxfp4_moe_gemv_f16 = "hix2_mxfp4_moe_gemv_f16",
                .mxfp4_moe_gemm_f16 = "hix2_mxfp4_moe_gemm_f16",
                .mxfp8_w8a16_gemv = "hix2_mxfp8_w8a16_gemv",
                .mxfp8_w8a16_gemm = "hix2_mxfp8_w8a16_gemm",
                .mxfp8_moe_w8a16_gemv = "hix2_mxfp8_moe_w8a16_gemv",
                .mxfp8_moe_w8a16_gemm = "hix2_mxfp8_moe_w8a16_gemm",
            }, .require_on_rocm);
            try kernel_bundle.loadOptionalInto(&out, device, mxfp_mod, .{
                .mxfp4_gemm_64x128_f16 = "hix2_mxfp4_gemm_64x128_f16",
                .mxfp4_moe_gemm_16x128_f16 = "hix2_mxfp4_moe_gemm_16x128_f16",
                .mxfp4_moe_gemm_32x128_f16 = "hix2_mxfp4_moe_gemm_32x128_f16",
                .mxfp8_w8a16_gemm_64x128 = "hix2_mxfp8_w8a16_gemm_64x128",
                .mxfp8_moe_w8a16_gemm_16x128 = "hix2_mxfp8_moe_w8a16_gemm_16x128",
                .mxfp8_moe_w8a16_gemm_32x128 = "hix2_mxfp8_moe_w8a16_gemm_32x128",
            }, .allow_missing);
            try kernel_bundle.loadOptionalInto(&out, device, m5_mod, .{
                .mxfp_moe_sort_1cta = "hix2_mistral5_mxfp_moe_sort_1cta",
            }, .require_on_rocm);
        }
        return out;
    }
};

pub const RankState = struct {
    rank: u32,
    dev_idx: u32,
    is_rdna2: bool,
    is_rdna3: bool,
    owns_q: bool,
    q: hal.QueueHandle,
    sig: hal.Signal,
    owns_sig: bool,
    sig_ptr: *hal.Signal,
    w: *weights_mod.DeepSeek41Weights,
    k: Ds41Kernels,
    remap_i32_k: ?hal.KernelDesc = null,
    mk_opt: ?mtp_mod.MtpKernels = null,
    engram_dequant_k: ?hal.KernelDesc = null,
    engram_gate_k: ?hal.KernelDesc = null,
    engram_copy_k: ?hal.KernelDesc = null,
    engram_fitq2: ?struct { kernels: fitq_loader_common.Fitq2Kernels, scratch: fitq2_projection.Scratch } = null,
    fitq2_expert_forward: ?fitq2_experts.Forward = null,
    fitq2_decode_stage: ?fitq2_experts.DecodeStage = null,
    fitq2_bytes: std.AutoHashMapUnmanaged(u64, u64) = .empty,
    fitq2_stage_overlap: ?fitq2_experts.DecodeStageOverlap = null,
    /// FITQ2 dense projections (`Ds41Mat.fitq2`): kernels plus activation scratch for the widest K.
    dense_fitq2: ?struct {
        kernels: fitq_loader_common.Fitq2Kernels,
        scratch: fitq2_projection.Scratch,
        twopass_va: u64 = 0,
        twopass_bytes: u64 = 0,
    } = null,
    dspark_concat_taps_k: ?hal.KernelDesc = null,
    engram_arena: ?VramArena = null,
    engram_buf_count: u8 = 2,
    engram_raw_q_s: [max_engram_span_bufs][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 })),
    engram_raw_sc_s: [max_engram_span_bufs][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 })),
    engram_emb_va: u64 = 0,
    engram_emb_size: usize = 0,
    engram_kv_va: u64 = 0,
    engram_kv_shard_va: u64 = 0,
    arch_spec_v: arch_spec.ArchSpec = arch_spec.specFor(.gfx1030),
    live_cus: u32 = 72,
    mla_max_split_k: u32 = 16,
    idx_sub_chunk: u32 = indexer_sub_chunk,
    scores_cap_floats: usize = 0,
    cand_idx_cap: u32 = 0,
    use_i8_idx: bool = false,
    cand_mask_compact_only: bool = false,

    scratch_arena: VramArena,
    ids_s: VramSlice,
    res_va: u64,
    gates_va: u64,
    prev_gates_va: u64,
    mhc_gates_shard_va: u64 = 0,
    mhc_part_va: u64,
    router_sc_va: u64,
    router_ch_va: u64,
    router_x_i8_va: u64 = 0,
    router_x_sc_va: u64 = 0,
    layer_in_va: u64,
    norm_out_va: u64,
    x_i8_va: u64,
    x_sc_va: u64,
    x_i8_alt_va: u64,
    x_sc_alt_va: u64,
    w_i8_pf_va: u64,
    w4a4_aq_va: u64 = 0,
    w4a4_sa_va: u64 = 0,
    w4a4_zp_va: u64 = 0,
    w4a4_wq_va: u64 = 0,
    w4a4_ws_va: u64 = 0,
    w4a4_sumq_va: u64 = 0,
    qr_va: u64,
    q_va: u64,
    kv_va: u64,
    q_idx_va: u64,
    q_idx_i8_va: u64 = 0,
    q_idx_sc_va: u64 = 0,
    w_idx_va: u64,
    scores_va: u64,
    cand_mask_va: u64,
    cand_idx_va: u64 = 0,
    cand_cnt_va: u64 = 0,
    idx_sel_shard_va: u64 = 0,
    selected_slots: [16]u64,
    o_va: u64,
    mla_part_o_va: u64,
    mla_part_lse_va: u64,
    mat_kv_va: u64 = 0,
    mat_kv_valid: bool = false,
    mat_kv_kv_ptr: usize = 0,
    mat_kv_owner: usize = 0,
    mat_kv_sel_va: u64 = 0,
    mat_kv_pos: u32 = 0,
    mat_kv_m: u32 = 0,
    mat_kv_k: u32 = 0,
    mat_kv_is_i8: bool = false,
    grouped_va: u64,
    delta_va: u64,
    comp_kv_tmp_va: u64,
    comp_kv_stage_va: u64 = 0,
    comp_gate_tmp_va: u64,
    eids_s: VramSlice,
    eweights_s: VramSlice,
    eids_offset: usize,
    eids_va: u64,
    eweights_va: u64,
    wave_eids_va: u64 = 0,
    wave_eweights_va: u64 = 0,
    moe_act_eids_va: u64,
    moe_act_offs_va: u64,
    moe_sorted_pairs_va: u64,
    moe_num_pad_va: u64,
    moe_chunks_va: u64,
    moe_slot_map_s: VramSlice,
    moe_sorted_ids_va: u64,
    moe_expert_ids_va: u64,
    moe_n_pad_va: u64,
    moe_cta_info_va: u64,
    moe_n_cta_va: u64,
    moe_groups_va: u64,
    moe_num_uniq_va: u64,
    gate_buf_va: u64,
    up_buf_va: u64,
    routed_out_va: u64,
    shared_out_va: u64,
    hidden_last_va: u64,
    logits_s: VramSlice,
    argmax_val_s: VramSlice,
    next_tok_s: VramSlice,
    mega_argmax_val_va: u64 = 0,
    mega_argmax_idx_va: u64 = 0,
    host_wave_rids: []u32 = &.{},
    host_wave_wts: []f32 = &.{},
    host_uniq_eids: []u32 = &.{},
    trellis_lut_e2m1_va: u64 = 0,
    trellis_lut_e4m3_va: u64 = 0,
    span_cap: u32 = 0,
    span_ids_s: VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    span_res_va: u64 = 0,
    span_gates_va: u64 = 0,
    span_prev_gates_va: u64 = 0,
    span_eids_s: VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    span_eweights_s: VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    span_sub_res_bytes: usize = 0,
    span_sub_gates_bytes: usize = 0,
    span_sub_eids_bytes: usize = 0,
    span_sub_eweights_bytes: usize = 0,
};

const MegaKvSessionSet = struct {
    kv_window_va: u64 = 0,
    init_m1_failed: bool = false,
    init_m6_failed: bool = false,
    init_m8_failed: bool = false,
    ext_engram_m1: bool = false,
    ext_engram_m6: bool = false,
    ext_engram_m8: bool = false,
    n_ranks: usize = 0,
    m1: [abi.HIX2_TP_MAX_WORLD]?megakernel.Ds41MegakernelSession = @splat(null),
    m6: [abi.HIX2_TP_MAX_WORLD]?megakernel.Ds41VerifyMegakernelSession = @splat(null),
    m8: [abi.HIX2_TP_MAX_WORLD]?megakernel.Ds41VerifyM8MegakernelSession = @splat(null),

    fn deinit(self: *MegaKvSessionSet) void {
        for (0..self.n_ranks) |ri| {
            if (self.m1[ri]) |*s| s.deinit();
            self.m1[ri] = null;
            if (self.m6[ri]) |*s| s.deinit();
            self.m6[ri] = null;
            if (self.m8[ri]) |*s| s.deinit();
            self.m8[ri] = null;
        }
        self.n_ranks = 0;
        self.kv_window_va = 0;
        self.init_m1_failed = false;
        self.init_m6_failed = false;
        self.init_m8_failed = false;
    }
};

pub const SpotlightMlaArgs = struct {
    rank: usize,
    layer_idx: usize,
    q_va: u64,
    window_va: u64,
    recent_kv_va: u64,
    recent_pos_start: u32,
    main_kv_va: u64,
    selected_va: u64,
    res_va: u64,
    sink_va: u64,
    n_heads_loc: u32,
    head_dim: u32,
    rope_dim: u32,
    window_cap: u32,
    ratio: u32,
    selected_k: u32,
    selected_stride: u32,
    n_rows: u32,
    n_slots: u32,
    main_kv_is_i8: bool,
    q_m: u32,
    q_pos_start: u32,
};

pub const SpotlightHook = struct {
    ctx: *anyopaque,
    query_start: u32,
    query_end: u32,
    onMla: *const fn (ctx: *anyopaque, q: hal.QueueHandle, args: SpotlightMlaArgs) anyerror!void,
};

pub fn shouldSuppressFusedMhcCombine(hook: glp.HookPoint, layer_active: bool, is_ffn: bool) bool {
    if (!layer_active) return false;
    return if (is_ffn)
        hook == .ffn_out_pre_residual
    else
        (hook == .attn_out_pre_residual or hook == .hc_fold_pre_engram);
}

pub const SteerStepCtx = struct {
    active: bool = false,
    glp_active: bool = false,
    act_prog_active: bool = false,
    glp_hook: glp.HookPoint = .hc_fold_pre_engram,
    act_prog_hook: glp.HookPoint = .hc_fold_pre_engram,
    glp_ctxs: [abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx = @splat(.{}),
    act_prog_ctxs: [abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx = @splat(.{}),

    pub fn alphasVaForRank(self: SteerStepCtx, ri: usize) u64 {
        if (self.glp_active and self.glp_ctxs[ri].alphas_va != 0) return self.glp_ctxs[ri].alphas_va;
        if (self.act_prog_active and self.act_prog_ctxs[ri].alphas_va != 0) return self.act_prog_ctxs[ri].alphas_va;
        return 0;
    }

    pub fn masksVaForRank(self: SteerStepCtx, ri: usize) u64 {
        if (self.glp_active and self.glp_ctxs[ri].masks_va != 0) return self.glp_ctxs[ri].masks_va;
        if (self.act_prog_active and self.act_prog_ctxs[ri].masks_va != 0) return self.act_prog_ctxs[ri].masks_va;
        return 0;
    }

    fn wantsAttnHook(self: SteerStepCtx, steer_opt: *const ?DeepSeek41SteerRuntime, ap_opt: *const ?DeepSeek41ActProgRuntime, li: usize) bool {
        if (!self.active) return false;
        if (self.glp_active) {
            if (steer_opt.*) |*st| {
                if (st.isLayerActive(li) and shouldSuppressFusedMhcCombine(st.plan.hook_point, true, false)) return true;
            }
        }
        if (self.act_prog_active) {
            if (ap_opt.*) |*ap| {
                if (ap.isLayerActive(li) and shouldSuppressFusedMhcCombine(ap.hook_point, true, false)) return true;
            }
        }
        return false;
    }

    fn wantsFfnHook(self: SteerStepCtx, steer_opt: *const ?DeepSeek41SteerRuntime, ap_opt: *const ?DeepSeek41ActProgRuntime, li: usize) bool {
        if (!self.active) return false;
        if (self.glp_active) {
            if (steer_opt.*) |*st| {
                if (st.isLayerActive(li) and st.plan.hook_point == .ffn_out_pre_residual) return true;
            }
        }
        if (self.act_prog_active) {
            if (ap_opt.*) |*ap| {
                if (ap.isLayerActive(li) and ap.hook_point == .ffn_out_pre_residual) return true;
            }
        }
        return false;
    }

    fn wantsPostLayerHook(self: SteerStepCtx, steer_opt: *const ?DeepSeek41SteerRuntime, ap_opt: *const ?DeepSeek41ActProgRuntime, li: usize) bool {
        if (!self.active) return false;
        if (self.glp_active) {
            if (steer_opt.*) |*st| {
                if (st.isLayerActive(li) and (st.plan.hook_point == .residual_stream_post_layer or st.plan.hook_point == .hc_fold_pre_engram)) return true;
            }
        }
        if (self.act_prog_active) {
            if (ap_opt.*) |*ap| {
                if (ap.isLayerActive(li) and (ap.hook_point == .residual_stream_post_layer or ap.hook_point == .hc_fold_pre_engram)) return true;
            }
        }
        return false;
    }
};

/// Per-rank GLP v1-v5 activation steering runtime for DeepSeek-V4.1.
pub const DeepSeek41SteerRuntime = struct {
    allocator: std.mem.Allocator,
    plan: glp.SteeringPlan,
    default_alpha: f32,
    host_tok_alphas: []f32,
    ranks: [abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpRuntime = undefined,
    allocated_ranks: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false),
    tp_world: u32,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        hsaco_dir: []const u8,
        dev_indices: []const u32,
        mc: *const model_config.ModelConfig,
        max_chunk: u32,
        steer_file: []const u8,
        steer_alpha: ?f32,
        steer_layers: ?[]const u8,
        steer_allow_hook_mismatch: bool,
        mem_kind: hal.MemKind,
    ) !DeepSeek41SteerRuntime {
        if (dev_indices.len == 0 or dev_indices.len > abi.HIX2_TP_MAX_WORLD) return error.UnsupportedTpWorld;
        const filter_opt: ?[]bool = if (steer_layers) |ls|
            try glp.parseLayerFilter(allocator, ls, mc.num_hidden_layers)
        else
            null;
        defer if (filter_opt) |lf| allocator.free(lf);

        const table = ds41_cfg.glpHookTable(mc);
        var owned_by_rt = false;
        var plan = try glp.loadFromFile(allocator, io, steer_file, table.loadOptions(
            mc.num_hidden_layers,
            steer_allow_hook_mismatch,
            filter_opt,
        ));
        errdefer if (!owned_by_rt) plan.deinit();
        try table.validatePlan(&plan);

        const default_alpha: f32 = steer_alpha orelse plan.alpha_default;
        plan.alpha_default = default_alpha;
        const max_m: usize = @max(@as(usize, @intCast(max_chunk)), 64);
        const host_tok_alphas = try allocator.alloc(f32, max_m);
        errdefer if (!owned_by_rt) allocator.free(host_tok_alphas);
        @memset(host_tok_alphas, default_alpha);

        var rt = DeepSeek41SteerRuntime{
            .allocator = allocator,
            .plan = plan,
            .default_alpha = default_alpha,
            .host_tok_alphas = host_tok_alphas,
            .tp_world = @intCast(dev_indices.len),
        };
        owned_by_rt = true;
        errdefer rt.deinit();

        for (dev_indices, 0..) |dev_idx, r| {
            const kernels = try glp_runtime.GlpKernels.load(device, allocator, io, dev_idx, hsaco_dir);
            rt.ranks[r] = try glp_runtime.GlpRuntime.initEx(
                allocator,
                device,
                dev_idx,
                kernels,
                &rt.plan,
                @intCast(max_m),
                mem_kind,
            );
            rt.allocated_ranks[r] = true;
        }
        return rt;
    }

    pub fn deinit(self: *DeepSeek41SteerRuntime) void {
        const w: usize = @intCast(self.tp_world);
        for (0..w) |r| {
            if (self.allocated_ranks[r]) {
                self.ranks[r].deinit();
                self.allocated_ranks[r] = false;
            }
        }
        self.allocator.free(self.host_tok_alphas);
        self.plan.deinit();
    }

    pub fn isLayerActive(self: *const DeepSeek41SteerRuntime, layer: usize) bool {
        return self.plan.enabled and layer < self.plan.layer_active.len and self.plan.layer_active[layer];
    }

    pub fn activeForAlpha(self: *const DeepSeek41SteerRuntime, alpha: f32) bool {
        return self.plan.enabled and (alpha != 0.0 or self.plan.mode.isV5());
    }

    pub fn cacheSalt(self: *const DeepSeek41SteerRuntime, req_alpha: ?f32, req_layer_mask: ?[2]u64) u128 {
        return self.ranks[0].cacheSalt(req_alpha, req_layer_mask);
    }

    pub fn prepareStepUniform(
        self: *DeepSeek41SteerRuntime,
        m_tokens: u32,
        req_alpha: ?f32,
        out_ctxs: *[abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx,
    ) !void {
        const alpha = req_alpha orelse self.default_alpha;
        const w: usize = @intCast(self.tp_world);
        for (0..w) |r| {
            out_ctxs[r] = try self.ranks[r].prepareStepUniform(m_tokens, alpha, null);
        }
    }

    pub fn prepareStepSlices(
        self: *DeepSeek41SteerRuntime,
        tok_alphas: []const f32,
        out_ctxs: *[abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx,
    ) !void {
        const w: usize = @intCast(self.tp_world);
        for (0..w) |r| {
            out_ctxs[r] = try self.ranks[r].prepareStepSlices(tok_alphas, null);
        }
    }

    pub fn prepareStepOptSlices(
        self: *DeepSeek41SteerRuntime,
        tok_alphas: []const ?f32,
        out_ctxs: *[abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx,
    ) !void {
        if (tok_alphas.len > self.host_tok_alphas.len) {
            self.host_tok_alphas = try self.allocator.realloc(self.host_tok_alphas, tok_alphas.len);
        }
        for (tok_alphas, 0..) |a_opt, i| {
            self.host_tok_alphas[i] = a_opt orelse self.default_alpha;
        }
        try self.prepareStepSlices(self.host_tok_alphas[0..tok_alphas.len], out_ctxs);
    }
};

/// Per-rank Activation-Space Programming (ASP) runtime for DeepSeek-V4.1.
pub const DeepSeek41ActProgRuntime = struct {
    allocator: std.mem.Allocator,
    hook_point: glp.HookPoint,
    default_alpha: f32,
    layer_active: []bool,
    layer_mask_words: [2]u64,
    static_salt_digest: [32]u8,
    host_tok_alphas: []f32,
    ranks: [abi.HIX2_TP_MAX_WORLD]glp_runtime.ActProgRuntime = undefined,
    allocated_ranks: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false),
    tp_world: u32,

    pub fn validateForModel(
        mc: *const model_config.ModelConfig,
        prog: *const glp.ActProg,
        hook_point: glp.HookPoint,
    ) !void {
        const table = ds41_cfg.glpHookTable(mc);
        if ((table.supported_hooks_mask & hook_point.bit()) == 0 and hook_point != table.default_hook) {
            return error.GlpHookUnsupportedForModel;
        }
        const eff_hc: u32 = @max(@as(u32, 1), mc.hc_count);
        const is_single_row_hook = (hook_point == .attn_out_pre_residual or hook_point == .ffn_out_pre_residual);
        if (prog.stream_conv == .concat and (hook_point == .hc_fold_pre_engram or is_single_row_hook)) {
            return error.GlpCannotArmCompanionWriter;
        }
        const expected_d: u32 = if (prog.stream_conv == .concat)
            mc.hidden_size * eff_hc
        else
            mc.hidden_size;
        if (prog.hidden_size != expected_d) return error.ActProgInvalidHiddenSize;
        if (!is_single_row_hook and @max(@as(u32, 1), prog.hc_count) != eff_hc) {
            return error.ActProgInvalidHiddenSize;
        }
        try glp.validateActProg(prog.insts, prog.vecs, prog.n_vecs, prog.hidden_size);
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        hsaco_dir: []const u8,
        dev_indices: []const u32,
        mc: *const model_config.ModelConfig,
        max_chunk: u32,
        prog: *const glp.ActProg,
        hook_point: glp.HookPoint,
        layer_active_in: []const bool,
        default_alpha: f32,
        alloc_probe_out: bool,
        mem_kind: hal.MemKind,
    ) !DeepSeek41ActProgRuntime {
        if (dev_indices.len == 0 or dev_indices.len > abi.HIX2_TP_MAX_WORLD) return error.UnsupportedTpWorld;
        try validateForModel(mc, prog, hook_point);
        var owned_by_rt = false;
        const n_layers: usize = @min(layer_active_in.len, glp.MAX_LAYERS);
        const layer_active = try allocator.alloc(bool, n_layers);
        errdefer if (!owned_by_rt) allocator.free(layer_active);
        @memcpy(layer_active, layer_active_in[0..n_layers]);

        var mask_words: [2]u64 = .{ 0, 0 };
        for (layer_active, 0..) |act, li| {
            if (act) mask_words[li >> 6] |= (@as(u64, 1) << @intCast(li & 63));
        }

        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update("hix2.asp.v1");
        hasher.update(&[_]u8{@backingInt(hook_point)});
        hasher.update(&[_]u8{@backingInt(prog.stream_conv)});
        hasher.update(std.mem.sliceAsBytes(prog.insts));
        hasher.update(std.mem.sliceAsBytes(prog.vecs));
        var static_digest: [32]u8 = undefined;
        hasher.final(&static_digest);

        const max_m: usize = @max(@as(usize, @intCast(max_chunk)), 64);
        const host_tok_alphas = try allocator.alloc(f32, max_m);
        errdefer if (!owned_by_rt) allocator.free(host_tok_alphas);
        @memset(host_tok_alphas, default_alpha);

        var rt = DeepSeek41ActProgRuntime{
            .allocator = allocator,
            .hook_point = hook_point,
            .default_alpha = default_alpha,
            .layer_active = layer_active,
            .layer_mask_words = mask_words,
            .static_salt_digest = static_digest,
            .host_tok_alphas = host_tok_alphas,
            .tp_world = @intCast(dev_indices.len),
        };
        owned_by_rt = true;
        errdefer rt.deinit();

        for (dev_indices, 0..) |dev_idx, r| {
            const kernels = try glp_runtime.GlpKernels.load(device, allocator, io, dev_idx, hsaco_dir);
            rt.ranks[r] = try glp_runtime.ActProgRuntime.initEx(
                allocator,
                device,
                dev_idx,
                kernels,
                prog,
                default_alpha,
                mask_words,
                @intCast(max_m),
                alloc_probe_out,
                mem_kind,
            );
            rt.allocated_ranks[r] = true;
        }
        return rt;
    }

    pub fn deinit(self: *DeepSeek41ActProgRuntime) void {
        const w: usize = @intCast(self.tp_world);
        for (0..w) |r| {
            if (self.allocated_ranks[r]) {
                self.ranks[r].deinit();
                self.allocated_ranks[r] = false;
            }
        }
        self.allocator.free(self.host_tok_alphas);
        self.allocator.free(self.layer_active);
    }

    pub fn isLayerActive(self: *const DeepSeek41ActProgRuntime, layer: usize) bool {
        return layer < self.layer_active.len and self.layer_active[layer];
    }

    pub fn activeForAlpha(self: *const DeepSeek41ActProgRuntime, alpha: f32) bool {
        return alpha != 0.0 or (self.ranks[0].flags & abi.HIX2_ACT_PROG_ARG_FLAG_ALLOW_ZERO_ALPHA) != 0;
    }

    pub fn cacheSalt(self: *const DeepSeek41ActProgRuntime, req_alpha: ?f32) u128 {
        const alpha_eff = req_alpha orelse self.default_alpha;
        if (alpha_eff == 0.0 and (self.ranks[0].flags & abi.HIX2_ACT_PROG_ARG_FLAG_ALLOW_ZERO_ALPHA) == 0) return 0;
        if ((self.layer_mask_words[0] | self.layer_mask_words[1]) == 0) return 0;
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update(&self.static_salt_digest);
        var buf: [20]u8 = undefined;
        std.mem.writeInt(u64, buf[0..8], self.layer_mask_words[0], .little);
        std.mem.writeInt(u64, buf[8..16], self.layer_mask_words[1], .little);
        std.mem.writeInt(u32, buf[16..20], glp.canonicalF32Bits(alpha_eff), .little);
        hasher.update(&buf);
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const salt = std.mem.readInt(u128, digest[0..16], .little);
        return if (salt == 0) 1 else salt;
    }

    pub fn prepareStepUniform(
        self: *DeepSeek41ActProgRuntime,
        m_tokens: u32,
        req_alpha: ?f32,
        out_ctxs: *[abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx,
    ) !void {
        const alpha = req_alpha orelse self.default_alpha;
        const w: usize = @intCast(self.tp_world);
        for (0..w) |r| {
            out_ctxs[r] = try self.ranks[r].prepareStepUniform(m_tokens, alpha, null);
        }
    }

    pub fn prepareStepSlices(
        self: *DeepSeek41ActProgRuntime,
        tok_alphas: []const f32,
        out_ctxs: *[abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx,
    ) !void {
        const w: usize = @intCast(self.tp_world);
        for (0..w) |r| {
            out_ctxs[r] = try self.ranks[r].prepareStepSlices(tok_alphas, null);
        }
    }

    pub fn prepareStepOptSlices(
        self: *DeepSeek41ActProgRuntime,
        tok_alphas: []const ?f32,
        out_ctxs: *[abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx,
    ) !void {
        if (tok_alphas.len > self.host_tok_alphas.len) {
            self.host_tok_alphas = try self.allocator.realloc(self.host_tok_alphas, tok_alphas.len);
        }
        for (tok_alphas, 0..) |a_opt, i| {
            self.host_tok_alphas[i] = a_opt orelse self.default_alpha;
        }
        try self.prepareStepSlices(self.host_tok_alphas[0..tok_alphas.len], out_ctxs);
    }

    pub fn submitSite(
        self: *const DeepSeek41ActProgRuntime,
        ri: usize,
        q: hal.QueueHandle,
        graph: ?*aql_graph.AqlGraph,
        capturing: bool,
        step_ctx: glp_runtime.GlpStepCtx,
        layer: u32,
        m_tokens: u32,
        x_io_va: u64,
        dtype: glp_runtime.TensorDtype,
        is_single_row_buf: bool,
    ) !void {
        const ap = &self.ranks[ri];
        if (m_tokens == 0 or layer >= glp.MAX_LAYERS) return;
        if (!is_single_row_buf) {
            return ap.submit(q, graph, capturing, step_ctx, layer, m_tokens, x_io_va, dtype, true);
        }
        // Single-row companion/pre-residual buffers (e.g. delta_va [M, H]) must force hc_count=1 / single stream.
        const alphas_va: u64 = if (step_ctx.alphas_va != 0) step_ctx.alphas_va else ap.ctrl.tok_alphas_bufs[step_ctx.io_slot].va;
        const masks_va: u64 = if (step_ctx.masks_va != 0) step_ctx.masks_va else ap.ctrl.tok_layer_masks_bufs[step_ctx.io_slot].va;
        const args = glp_runtime.ActProgArgs{
            .x_io_va = x_io_va,
            .insts_va = ap.insts_buf.va,
            .vecs_va = if (ap.vecs_buf) |vb| vb.va else 0,
            .tok_alphas_va = alphas_va,
            .tok_layer_masks_va = masks_va,
            .probe_out_va = if (ap.probe_out_buf) |pb| pb.va else 0,
            .n_insts = ap.n_insts,
            .n_vecs = ap.n_vecs,
            .alpha = ap.ctrl.alpha_default,
            .m_tokens = m_tokens,
            .hidden_size = ap.hidden_size,
            .hc_count = 1,
            .stream_conv = @backingInt(glp.StreamConvention.single),
            .layer_idx = layer,
            .flags = ap.flags,
        };
        const kern = ap.kernels.selectActProg(dtype);
        try ap.device.submitKernelEx(
            q,
            kern,
            .{ m_tokens, 1, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&args),
            null,
            .{ .barrier = true },
        );
        if (capturing) {
            if (graph) |g| {
                try g.recordPatch(0, @offsetOf(glp_runtime.ActProgArgs, "tok_alphas_va"), .glp_alphas_va_u64);
                try g.recordPatch(0, @offsetOf(glp_runtime.ActProgArgs, "tok_layer_masks_va"), .glp_masks_va_u64);
            }
        }
    }
};

pub const PROF_BUCKET_COUNT: usize = 14;
pub const StepPath = enum(u8) { eager = 0, graph = 1, mega = 2 };

pub const RankSkewSummary = struct {
    slowest_work_rank: usize = 0,
    slowest_work_ms: f64 = 0.0,
    fastest_work_ms: f64 = 0.0,
    work_skew_ms: f64 = 0.0,
    slowest_moe_rank: usize = 0,
    slowest_moe_ms: f64 = 0.0,
    max_ar2_rank: usize = 0,
    max_ar2_ms: f64 = 0.0,
    min_ar2_ms: f64 = 0.0,
    ar2_spread_ms: f64 = 0.0,
};

/// Summarizes cross-rank work skew and `ar2` barrier wait imbalance from
/// per-rank phase timings (`buckets 0..11` = pre-`ar2` work, `8..11` = MoE,
/// `12` = `ar2` barrier wait). Zero-allocation and safe for any rank count.
pub fn computeRankSkewSummary(rank_ms: []const [PROF_BUCKET_COUNT]f64) RankSkewSummary {
    if (rank_ms.len == 0) return .{};
    var out: RankSkewSummary = .{};
    var min_work: f64 = std.math.inf(f64);
    var min_ar2: f64 = std.math.inf(f64);
    for (rank_ms, 0..) |rm, ri| {
        var work: f64 = 0.0;
        for (rm[0..12]) |v| work += v;
        const moe = rm[8] + rm[9] + rm[10] + rm[11];
        const ar2 = rm[12];
        if (ri == 0 or work > out.slowest_work_ms) {
            out.slowest_work_ms = work;
            out.slowest_work_rank = ri;
        }
        if (work < min_work) min_work = work;
        if (ri == 0 or moe > out.slowest_moe_ms) {
            out.slowest_moe_ms = moe;
            out.slowest_moe_rank = ri;
        }
        if (ri == 0 or ar2 > out.max_ar2_ms) {
            out.max_ar2_ms = ar2;
            out.max_ar2_rank = ri;
        }
        if (ar2 < min_ar2) min_ar2 = ar2;
    }
    out.fastest_work_ms = if (std.math.isFinite(min_work)) min_work else 0.0;
    out.work_skew_ms = @max(0.0, out.slowest_work_ms - out.fastest_work_ms);
    out.min_ar2_ms = if (std.math.isFinite(min_ar2)) min_ar2 else 0.0;
    out.ar2_spread_ms = @max(0.0, out.max_ar2_ms - out.min_ar2_ms);
    return out;
}

pub const Runner = struct {
    d7_native: ?*@import("dspine_native.zig").Native = null,
    d7_prompt: usize = 0,
    d7_active_slot: usize = 0,
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    is_metal: bool,
    rcfg: RunnerConfig,
    fitq2_prefill: fitq2_projection.Prefill = .base,
    fitq2_prefill_tile: fitq2_projection.PrefillTile = .base,
    prof_phases: bool = false,
    prof_prefill: bool = false,
    fitq2_pf_detail: bool = false,
    pair_schedule: ?*PairSchedule = null,
    pf_options: packed struct {
        overlap: bool = false,
        fences: bool = false,
        early: bool = false,
        expanded: bool = false,
        parallel: bool = false,
        wide: bool = false,
        dual: bool = false,
    } = .{},
    span_shared_predecoded: bool = false,
    prof_sys_freq: u64 = 100_000_000,
    prof_ts_sigs: []hal.Signal = &.{},
    prof_ts_buckets: []u8 = &.{},
    prof_session: ?*prof_mod.ProfSession = null,
    mega_prof_buf: ?hal.GpuBuf = null,
    last_step_path: StepPath = .eager,
    last_engram_host_ms: f64 = 0.0,
    last_d2h_sync_ms: f64 = 0.0,
    prof_decode_from: u32 = 0,
    prof_decode_remaining: u8 = 0,
    prof_other_rank_sigs: []hal.Signal = &.{},
    prof_prefill_all_ranks_sampled: bool = false,
    w4a4_prefill: bool = false,
    fitq2_wide_groups: bool = false,
    fitq2_taper: bool = false,
    fitq2_prefix_kv_only: bool = false,
    tail_pass: ?TailPass = null,
    fitq2_dense_verify: bool = false,
    fitq2_stage_min_uses: u8 = 1,
    fitq2_mask_copy: bool = false,
    fitq2_pair_issue: bool = false,
    fitq2_copy_blocks: u8 = 16,
    fitq2_pipelined_copy: bool = false,
    fitq2_gate_first: bool = false,
    fitq2_verify_pipe: bool = false,
    fitq2_resident_first: bool = false,
    fitq2_frequency: bool = false,
    fitq2_adaptive_loan: bool = false,
    fitq2_ev_baseline_ms: u64 = 0,
    fitq2_ev_baseline_set: bool = false,
    fitq2_ev_delta_last: u64 = 0,
    fitq2_ev_last_poll_ns: i128 = 0,
    fitq2_ev_freeze_logged: bool = false,
    // Expert pages in idle KV contexts and idle spanned prompt-arena tail,
    // with independent per-rank plans so the prompt-arena slot can use up to
    // KvLoan.max_pages per layer even when KV contexts fit fewer.
    fitq2_kv_plans: [4]?fitq2_experts.KvLoan.Plan = @splat(null),
    fitq2_scratch_plans: [4]?fitq2_experts.KvLoan.Plan = @splat(null),
    fitq2_kv_leases: [4]fitq2_experts.KvLoan.Leases = @splat(.{}),
    fitq2_scratch_loan_slot: ?usize = null,
    fitq2_scratch_loan_logged: bool = false,
    fitq2_preserve_hot: bool = false,
    fitq2_preserved: [4]u64 = @splat(0),
    fitq2_host_reduce: bool = false,
    fitq2_tile_verify: bool = false,
    fitq2_plain8: bool = false,
    fitq2_reuse8: bool = false,
    fitq2_row_select: bool = false,
    fitq2_joint16: bool = false,
    fitq2_solo9: bool = false,
    fitq2_reference_split: bool = false,
    fitq2_greedy_order: bool = false,
    fitq2_ordered_verify: bool = false,
    fitq_trace: ?*FitqTrace = null,
    fitq2_joint_profile: bool = false,
    fitq2_joint_shardq: bool = false,
    fitq2_cpu_tail: ?*Fitq2CpuTailState = null,
    fitq2_solo_index: bool = false,
    fitq2_narrow_index: bool = false,
    fitq2_gate_norm: bool = false,
    fitq2_limit_gate: bool = false,
    fitq2_group_index_supported: bool = false,
    fitq2_joint_mla: bool = false,
    joint_mla_logged: bool = false,
    joint_mla_calls: u64 = 0,
    fitq2_rope_batch: bool = false,
    joint_mla_check: bool = false,
    joint_mla_checked: [3][4]u32 = @splat(@splat(0)),
    fitq2_group_index: bool = false,
    fitq2_grid24: bool = false,
    fitq2_head24: bool = false,
    fitq2_check_index: bool = false,
    fitq2_index_checks: u32 = 0,
    fitq2_group_logged: [2]bool = .{ false, false },
    fitq2_shardq_widest: u32 = 0,
    fitq2_byte_cache: bool = false,
    fitq2_compact_groups: bool = false,
    fitq2_expert48: bool = false,
    fitq2_defer_engram: bool = false,
    dlc_bypass_mode: hi2_cache_hint.DlcBypassMode = .auto,
    m1_kernel_override: u8 = 0,
    i8_idx_mode: util.env.AutoToggle = .auto,
    kv_i8_mode: util.env.AutoToggle = .auto,
    mega_mode: util.env.AutoToggle = .auto,
    shared_shard_mode: weights_mod.SharedShardMode = .exact,
    router_i8_mode: util.env.AutoToggle = .auto,
    mhc_tile_mode: util.env.AutoToggle = .auto,
    ranks: []RankState,
    fitq2_decode_tp_group: ?tp_group_mod.TpGroup = null,
    tp_group: ?tp_group_mod.TpGroup = null,
    tp_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
    host_rids: []i32 = &.{},
    host_wts: []f32 = &.{},
    eids_host: []i32 = &.{},
    engram_row_ids_host: []u64 = &.{},
    engram_row_slot_stride: usize = 0,
    engram_async_slots: [2]AsyncEngramState = .{ .{}, .{} },
    prefetch_eng: PrefetchEngramState = .{},
    dspark_taps_va: u64 = 0,
    rank_dspark_taps_va: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    verify_logits_cap: usize = 1,

    // Kept for rank-0 scratch accounting compatibility
    scratch_arena: VramArena,
    decode_graphs: [8]KvDecodeGraphSet = @splat(.{}),
    next_graph_slot: usize = 0,
    verify_graphs: [4]KvVerifyGraphSet = @splat(.{}),
    next_verify_graph_slot: usize = 0,
    mega_sessions: [8]MegaKvSessionSet = @splat(.{}),
    next_mega_slot: usize = 0,
    total_megakernel_steps: u64 = 0,
    mega_profile_va: u64 = 0,
    mega_rank_profile_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    spotlight: ?SpotlightHook = null,
    steer: ?DeepSeek41SteerRuntime = null,
    act_prog: ?DeepSeek41ActProgRuntime = null,
    resid_capture: ?ResidCapture = null,
    expert_profile_sampler: ?ExpertProfileSampler = null,

    pub const ExpertProfileSampler = struct {
        pub const max_sample_tokens: u32 = 8;
        pub const default_decode_stride: u64 = 8;
        pub const flush_interval_samples: u32 = 64;

        allocator: std.mem.Allocator,
        profile: *expert_profile_mod.ExpertProfile,
        save_path: []u8,
        perms: [][]u32,
        dev_buf: hal.GpuBuf,
        host_buf: []u32,
        num_layers: u32,
        top_k: u32,
        layer_stride_elems: usize,
        decode_stride: u64 = default_decode_stride,
        sample_draft_phase: bool = false,
        step_counter: u64 = 0,
        samples_since_flush: u32 = 0,
        pending_valid: bool = false,
        pending_phase: expert_profile_mod.Phase = .decode,
        pending_tok_sample: u32 = 0,

        pub fn deinit(self: *ExpertProfileSampler, device: hal.DeviceHAL) void {
            device.freeMem(self.dev_buf);
            self.allocator.free(self.host_buf);
            self.allocator.free(self.save_path);
        }

        pub fn shouldSample(self: *ExpertProfileSampler, m_tokens: u32, is_batch: bool, is_verify: bool) ?expert_profile_mod.Phase {
            if (m_tokens >= 64) return .prefill;
            const n = self.step_counter;
            self.step_counter +%= 1;
            const stride = @max(@as(u64, 1), self.decode_stride);
            if ((n % stride) != 0) return null;
            if (is_batch) return .mixed;
            if (is_verify) return if (self.sample_draft_phase) .draft else .decode;
            return .decode;
        }
    };

    pub fn attachExpertProfile(
        self: *Runner,
        profile: *expert_profile_mod.ExpertProfile,
        save_path: []const u8,
        perms: [][]u32,
    ) !void {
        if (save_path.len == 0 or self.ranks.len == 0) return error.InvalidArgs;
        const rk0 = &self.ranks[0];
        const mc = &rk0.w.mc;
        const nl: u32 = mc.num_hidden_layers;
        const tk: u32 = mc.num_experts_per_tok;
        if (nl == 0 or tk == 0) return error.InvalidArgs;
        const layer_stride_elems: usize = @as(usize, ExpertProfileSampler.max_sample_tokens) * @as(usize, tk);
        const total_elems: usize = try std.math.mul(usize, nl, layer_stride_elems);
        const total_bytes: usize = try std.math.mul(usize, total_elems, @sizeOf(u32));
        const path_dup = try self.allocator.dupe(u8, save_path);
        errdefer self.allocator.free(path_dup);
        const host_buf = try self.allocator.alloc(u32, total_elems);
        errdefer self.allocator.free(host_buf);
        const dev_buf = try self.device.allocMem(rk0.dev_idx, total_bytes, .device_cached);
        errdefer self.device.freeMem(dev_buf);
        if (self.expert_profile_sampler) |*old| old.deinit(self.device);
        self.expert_profile_sampler = .{
            .allocator = self.allocator,
            .profile = profile,
            .save_path = path_dup,
            .perms = perms,
            .dev_buf = dev_buf,
            .host_buf = host_buf,
            .num_layers = nl,
            .top_k = tk,
            .layer_stride_elems = layer_stride_elems,
        };
    }

    fn harvestExpertProfile(self: *Runner) void {
        const ep = if (self.expert_profile_sampler) |*s| s else return;
        if (!ep.pending_valid) return;
        ep.pending_valid = false;
        const n_pairs: usize = @as(usize, ep.pending_tok_sample) * @as(usize, ep.top_k);
        if (n_pairs == 0) return;
        self.device.copyD2H(std.mem.sliceAsBytes(ep.host_buf), ep.dev_buf, 0) catch |err| {
            std.debug.print("[dsv41-profile] copyD2H failed: {s}\n", .{@errorName(err)});
            return;
        };
        for (0..ep.num_layers) |li| {
            const base = li * ep.layer_stride_elems;
            const perm: ?[]const u32 = if (li < ep.perms.len) ep.perms[li] else null;
            ep.profile.recordSliceMapped(ep.pending_phase, li, ep.host_buf[base .. base + n_pairs], perm, 1);
        }
        ep.profile.recordPhaseTokens(ep.pending_phase, ep.pending_tok_sample);
        ep.samples_since_flush +|= 1;
        if (ep.samples_since_flush >= ExpertProfileSampler.flush_interval_samples) {
            self.flushExpertProfile();
        }
    }

    pub fn flushExpertProfile(self: *Runner) void {
        const ep = if (self.expert_profile_sampler) |*s| s else return;
        if (ep.samples_since_flush == 0) return;
        ep.profile.saveAtomicMerge(self.io, ep.save_path) catch |err| {
            std.debug.print("[dsv41-profile] saveAtomicMerge({s}) failed: {s}\n", .{ ep.save_path, @errorName(err) });
            return;
        };
        ep.profile.resetCounts();
        ep.samples_since_flush = 0;
    }

    pub const ResidCapture = struct {
        allocator: std.mem.Allocator,
        dir: []u8,
        dev_buf: hal.GpuBuf,
        host_bytes: []u8,
        num_layers: u32,
        hc_count: u32,
        hidden_size: u32,
        seq: u64 = 0,

        pub fn deinit(self: *ResidCapture, device: hal.DeviceHAL) void {
            device.freeMem(self.dev_buf);
            self.allocator.free(self.host_bytes);
            self.allocator.free(self.dir);
        }
    };

    pub fn enableResidCapture(self: *Runner, io: std.Io, dir: []const u8) !void {
        if (dir.len == 0) return error.InvalidArgs;
        const rk0 = &self.ranks[0];
        const mc = &rk0.w.mc;
        const hc: u32 = @max(mc.hc_count, 4);
        const nl: u32 = mc.num_hidden_layers;
        const h: u32 = mc.hidden_size;
        const total_bytes: usize = @as(usize, nl) * hc * h * @sizeOf(f32);
        try std.Io.Dir.cwd().createDirPath(io, dir);
        const dir_dup = try self.allocator.dupe(u8, dir);
        errdefer self.allocator.free(dir_dup);
        const host_bytes = try self.allocator.alloc(u8, total_bytes);
        errdefer self.allocator.free(host_bytes);
        const dev_buf = try self.device.allocMem(rk0.dev_idx, total_bytes, .device_cached);
        errdefer self.device.freeMem(dev_buf);
        if (self.resid_capture) |*old| old.deinit(self.device);
        self.resid_capture = .{
            .allocator = self.allocator,
            .dir = dir_dup,
            .dev_buf = dev_buf,
            .host_bytes = host_bytes,
            .num_layers = nl,
            .hc_count = hc,
            .hidden_size = h,
        };
        std.debug.print("[hix2-capture] deepseek41 enabled residual capture dir={s} shape=[{d},{d},{d}] f32 ({d} KiB/prompt)\n", .{
            dir,
            nl,
            hc,
            h,
            total_bytes / 1024,
        });
    }

    fn flushResidCapture(self: *Runner, io: std.Io, prompt_tokens: u32) !void {
        const rc = if (self.resid_capture) |*r| r else return;
        try self.device.copyD2H(rc.host_bytes, rc.dev_buf, 0);
        const saved_seq, const saved_path = try writeResidCaptureExclusive(self.allocator, io, rc.dir, &rc.seq, rc.host_bytes);
        defer self.allocator.free(saved_path);
        std.debug.print("[hix2-capture] seq={d} prompt_tokens={d} layers={d} hc={d} hidden={d} file={s}\n", .{
            saved_seq,
            prompt_tokens,
            rc.num_layers,
            rc.hc_count,
            rc.hidden_size,
            saved_path,
        });
    }

    pub fn writeResidCaptureExclusive(
        allocator: std.mem.Allocator,
        io: std.Io,
        dir: []const u8,
        seq: *u64,
        data: []const u8,
    ) !struct { u64, []u8 } {
        while (true) {
            const path = try std.fmt.allocPrint(allocator, "{s}/capture_{d:0>6}.f32", .{ dir, seq.* });
            const file = std.Io.Dir.cwd().createFile(io, path, .{ .exclusive = true }) catch |err| switch (err) {
                error.PathAlreadyExists => {
                    allocator.free(path);
                    seq.* += 1;
                    continue;
                },
                else => {
                    allocator.free(path);
                    return err;
                },
            };
            errdefer {
                file.close(io);
                std.Io.Dir.cwd().deleteFile(io, path) catch {};
                allocator.free(path);
            }
            try file.writeStreamingAll(io, data);
            file.close(io);
            const used_seq = seq.*;
            seq.* += 1;
            return .{ used_seq, path };
        }
    }

    pub fn sharedInterDim(mc: *const model_config.ModelConfig) u32 {
        return if (mc.shared_expert_intermediate_size > 0) mc.shared_expert_intermediate_size else mc.intermediate_size;
    }

    pub fn maxCompressedLen(mc: *const model_config.ModelConfig, max_seq_len: u32) usize {
        var min_ratio: u32 = if (mc.kv_source_layer_ids_len > 0) std.math.maxInt(u32) else 1;
        if (mc.kv_source_layer_ids_len > 0) {
            for (0..mc.kv_source_layer_ids_len) |oi| {
                const lid: u32 = @intCast(@max(mc.kv_source_layer_ids[oi], 0));
                min_ratio = @min(min_ratio, @max(ds41_cfg.compressRatioAt(mc, lid), 1));
            }
        }
        return (max_seq_len + min_ratio - 1) / min_ratio + 8;
    }

    pub fn estimateScratchBytes(mc: *const model_config.ModelConfig, rcfg: RunnerConfig) usize {
        return estimateScratchBytesEx(mc, rcfg, 1, 0, true, true, true, .hi2_v6);
    }

    pub fn estimateScratchBytesEx(
        mc: *const model_config.ModelConfig,
        rcfg: RunnerConfig,
        tp_world: u32,
        tp_rank: u32,
        is_metal: bool,
        has_engram: bool,
        has_mtp: bool,
        quant_mode: weights_mod.QuantMode,
    ) usize {
        return estimateScratchBytesForInit(
            mc,
            rcfg,
            tp_world,
            tp_rank,
            is_metal,
            has_engram,
            has_mtp,
            quant_mode,
            null,
        );
    }

    pub fn estimateScratchBytesForInit(
        mc: *const model_config.ModelConfig,
        rcfg: RunnerConfig,
        tp_world: u32,
        tp_rank: u32,
        is_metal: bool,
        has_engram: bool,
        has_mtp: bool,
        quant_mode: weights_mod.QuantMode,
        cand_mask_bytes_override: ?usize,
    ) usize {
        const m: usize = rcfg.max_chunk;
        const h: usize = mc.hidden_size; // 5120
        const hc: usize = @max(mc.hc_count, 4);
        const tk: usize = @max(mc.num_experts_per_tok, 6);
        const plan = weights_mod.planTpShardingEx(
            mc,
            tp_world,
            tp_rank,
            weights_mod.sharedShardModeFromEnv(util.env.getDsv41SharedShardMode()),
        ) catch weights_mod.TpShardPlan{
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .n_heads_local = @max(@as(u32, 1), mc.num_attention_heads / @max(tp_world, 1)),
            .head_start = 0,
            .o_groups_local = @max(@as(u32, 1), ds41_cfg.oGroups(mc) / @max(tp_world, 1)),
            .o_group_start = 0,
            .shared_active = true,
            .shared_sharded = false,
            .shared_inter_local = sharedInterDim(mc),
            .shared_inter_start = 0,
            .moe_is_ep = false,
            .n_experts_local = @max(@as(u32, 1), mc.n_routed_experts),
            .moe_inter_local = mc.intermediate_size,
            .moe_inter_start = 0,
        };
        const n_heads_loc: usize = plan.n_heads_local;
        const o_groups_loc: usize = plan.o_groups_local;
        const o_tot_loc: usize = o_groups_loc * mc.o_lora_rank;
        const inter_loc: usize = plan.moe_inter_local;
        const sh_inter_loc: usize = plan.shared_inter_local;
        const o_grp: usize = @max(o_groups_loc, 1);
        const o_grp_in_sz: usize = (n_heads_loc * mc.head_dim) / o_grp;
        const max_k: usize = @max(h, @max(mc.q_lora_rank, @max(o_tot_loc, @max(inter_loc, sh_inter_loc))));
        const nax_k: usize = @max(h, @max(mc.q_lora_rank, @max(ds41_cfg.oTotalRank(mc), @max(mc.intermediate_size, sharedInterDim(mc)))));
        const x_i8_elems: usize = @max(tk * max_k, o_grp * o_grp_in_sz);
        const x_sc_slots: usize = @max(tk, o_grp);
        const w_i8_pf_bytes: usize = if (is_metal)
            @max(@as(usize, rcfg.nax_row_chunk) * nax_k, o_tot_loc * o_grp_in_sz)
        else
            2048 * nax_k;
        const gate_buf_bytes: usize = @max(m * tk * inter_loc, m * 2 * sh_inter_loc) * 2;
        const up_buf_bytes: usize = @max(m * tk * inter_loc, m * sh_inter_loc) * 2;
        const max_pairs: usize = m * tk;
        const ne: usize = @max(@as(usize, mc.n_routed_experts), 1);
        const need_i8_act = (quant_mode == .hi2_v6 or quant_mode == .trellismx);
        const max_comp_len = maxCompressedLen(mc, rcfg.max_seq_len);

        var tot: usize = 0;
        tot += m * 4 + 256; // ids
        tot += m * hc * h * 4 + 256; // res (f32: avoids FP16 65504 overflow on BOS/outliers)
        const gates_alloc_rows: usize = computeSelAllocRows(m, @max(tp_world, 1));
        tot += gates_alloc_rows * mhc_gates_cols * 4 * 2 + 512; // gates + prev_gates (padded to W * m_chunk)
        if (!is_metal and tp_world > 1) {
            tot += computeIdxSelShardRows(m, tp_world) * mhc_gates_cols * 4 + 256; // mhc_gates_shard_va
        }
        tot += m * 64 * 25 * 4 + 512; // mhc_part
        tot += m * ne * 4 * 2 + 512; // router scores + choices
        tot += m * h * 4 + m * h * 2 * 3 + 1024; // layer_in (f32), norm_out, delta, shared_out
        if (need_i8_act) {
            tot += m * x_i8_elems + 256; // x_i8
            tot += m * x_sc_slots * 4 + 256; // x_sc
            tot += m * @max(mc.q_lora_rank, @max(inter_loc, std.mem.alignForward(usize, sh_inter_loc, 64))) + 256; // x_i8_alt
            tot += m * 4 + 256; // x_sc_alt
        }
        if (is_metal or quant_mode == .hi2_v6) {
            tot += w_i8_pf_bytes + 256; // w_i8_pf
        }
        if (!is_metal and need_i8_act and util.env.getW4A4Prefill()) {
            const w4_g_a: usize = (nax_k + 31) / 32;
            tot += m * (nax_k / 2) + 256; // w4a4_aq
            tot += m * w4_g_a * 4 * 2 + 512; // w4a4_sa + w4a4_zp
            tot += 2048 * (nax_k / 2) + 256; // w4a4_wq
            tot += 2048 * w4_g_a * 2 * 2 + 512; // w4a4_ws (f16) + w4a4_sumq (i16)
        }
        if (quant_mode == .trellismx) {
            tot += 160 * 1024 + 512; // trellis_lut_e2m1 (32 KiB u32 + 64 KiB i8) + trellis_lut_e4m3 (64 KiB)
        }
        tot += m * mc.q_lora_rank * 2 + 256; // qr
        tot += m * n_heads_loc * mc.head_dim * 2 * 2 + 512; // q, o
        tot += m * mc.head_dim * 2 * 3 + 512; // kv, comp_kv_tmp, comp_gate_tmp
        const o_grp_in: usize = (n_heads_loc * mc.head_dim) / @max(o_groups_loc, 1);
        const q_idx_elems: usize = @max(@as(usize, mc.indexer_n_heads) * mc.indexer_head_dim, o_grp_in);
        tot += m * q_idx_elems * 2 + 256; // q_idx
        tot += m * mc.indexer_n_heads * 2 + 256; // w_idx
        const idx_sub_m: usize = @min(m, resolveIndexerSubChunk(arch_spec.specFor(.gfx1030), mc, rcfg.max_seq_len, rcfg.max_chunk));
        const crs_scratch: usize = if (is_metal and tp_world == 1 and mc.candidate_source_layer_id >= 0 and mc.candidate_topk_blocks > 0 and mc.candidate_topk_blocks <= 2048 and mc.candidate_block_size > 0)
            @as(usize, mc.candidate_topk_blocks) * @as(usize, mc.candidate_block_size)
        else
            0;
        const scores_elems: usize = @max(idx_sub_m * max_comp_len, @min(m, 8) * crs_scratch);
        tot += scores_elems * 4 + 256; // scores (sub-batched by derived indexer_sub_chunk, or <=8 * crs)
        const cand_mask_bytes: usize = cand_mask_bytes_override orelse (m * max_comp_len);
        if (cand_mask_bytes > 0) {
            tot += cand_mask_bytes + 256; // cand_mask (per-rank runner scratch, not per-slot KvState)
        }
        const cand_idx_cap_est: usize = if (!is_metal and mc.candidate_source_layer_id >= 0 and mc.candidate_topk_blocks > 0 and mc.candidate_block_size > 0)
            @min(max_comp_len, @as(usize, mc.candidate_topk_blocks) * @as(usize, mc.candidate_block_size))
        else
            0;
        const cand_idx_bytes_est: usize = if (cand_idx_cap_est > 0) std.mem.alignForward(usize, m * cand_idx_cap_est * 4, 256) else 0;
        if (cand_idx_cap_est > 0) {
            tot += cand_idx_bytes_est + m * 4 + 512; // compact cand_idx + cand_cnt
        }
        tot += m * @as(usize, mc.head_dim) * 2 + 256; // comp_kv_stage_va for kv_i8 / rkv / ring
        if (!is_metal) {
            tot += m * h + m * 4 + 512; // router_x_i8 + router_x_sc
            tot += m * @as(usize, mc.indexer_n_heads) * @as(usize, mc.indexer_head_dim) + m * @as(usize, mc.indexer_n_heads) * 4 + 512; // q_idx_i8 + q_idx_sc
            tot += @as(usize, megakernel.MEGA_MAX_M) * @as(usize, megakernel.MEGA_MAX_CTAS) * 4 * 2 + 512; // mega argmax val/idx
        }
        const sel_slots: usize = activeIndexSourceSlots(mc);
        const sel_alloc_rows: usize = computeSelAllocRows(m, @max(tp_world, 1));
        tot += sel_slots * sel_alloc_rows * mc.indexer_budget * 4 + 4096; // selected_slots (padded to W * m_chunk)
        if (!is_metal and tp_world > 1) {
            const shard_rows = computeIdxSelShardRows(m, tp_world);
            tot += shard_rows * mc.indexer_budget * 4 + 256; // idx_sel_shard_va
        }
        tot += m * o_tot_loc * 2 + 256; // grouped
        tot += m * tk * 4 * 4 + 1024; // eids, eweights, wave_eids, wave_eweights
        const max_moe_blocks: usize = @max(@as(usize, 512), (max_pairs + 512 * 32 + 3) / 4 + 64);
        const max_moe_chunks: usize = @max(ne, 512) + max_pairs / 64 + 64;
        tot += max_moe_blocks * 4 * 2 + 512 * 8 + (max_pairs + 512 * 32) * 4 + max_moe_chunks * 4 + @max(ne, 512) * 4 + 1024; // moe bucket/slot_map/chunk scratch
        tot += (max_pairs + ne * 32 + 64) * 4 + (max_pairs + ne + 64) * (4 + @sizeOf(abi.Hix2MoeCtaInfo)) + (if (rcfg.min_verify_logits_cap == 24) @as(usize, 144) else 128) * @sizeOf(abi.Hix2MoeUniqueGroup) + 2048; // RDNA MoE sort scratch
        tot += gate_buf_bytes + up_buf_bytes + 512; // gate_buf, up_buf
        tot += m * tk * h * 2 + 256; // routed_out
        tot += h * 2 + 256; // hidden_last
        const verify_cap: usize = @max(mtp_mod.MAX_DRAFT_BLOCK + 1, @as(usize, rcfg.min_verify_logits_cap));
        const head_vocab_loc: usize = if (plan.head_sharded) mc.vocab_size / @max(tp_world, 1) else if (tp_rank == 0) mc.vocab_size else 0;
        tot += verify_cap * h * 2 + 256; // hidden_last verify extension (all ranks for mega HIX2_DSV41_MEGA=1)
        if (head_vocab_loc > 0) {
            tot += verify_cap * head_vocab_loc * 4 + 256; // logits f32
            tot += verify_cap * 4 + 64; // argmax_val_s
        }
        if (has_mtp) {
            tot += m * @max(@as(usize, mc.dspark_target_layer_ids_len), 1) * h * 4 + 256; // dspark_taps (f32)
        }
        const mla_max_sk = estimateMlaSplitKMax(n_heads_loc, is_metal);
        const mla_part_m: usize = @max(@as(usize, 8), mtp_mod.MAX_DRAFT_BLOCK + 1);
        tot += mla_max_sk * mla_part_m * n_heads_loc * @as(usize, mc.head_dim) * 4 + 256; // mla_part_o
        tot += mla_max_sk * mla_part_m * n_heads_loc * 8 + 256; // mla_part_lse
        if (!is_metal and tp_world == 4 and mc.head_dim == 512) {
            tot += 8 * 512 * 512 * 2 + 256; // #307 mat_kv scratch (4 MiB/rank)
        }
        tot += verify_cap * 4 + 64 + 256; // next_tok
        const alias_engram_cand = canAliasEngramAndCand(mc, has_engram, rcfg.allow_tail_borrow, cand_idx_cap_est);
        if (has_engram) {
            const n_hash_cols: usize = (@max(mc.engram_max_ngram_size, 2) - 1) * @max(mc.engram_n_heads, 1);
            const engram_emb_est = std.mem.alignForward(usize, m * n_hash_cols * @max(mc.engram_head_dim, 256) * 2, 256);
            const engram_kv_est = std.mem.alignForward(usize, m * (hc + 1) * h * 2, 256);
            const engram_kv_shard_est: usize = if (tp_world > 1)
                std.mem.alignForward(usize, m * (((hc + 1) * h) / @max(tp_world, 1) + 32) * 2, 256)
            else
                0;
            const engram_total_est = engram_emb_est + engram_kv_est + engram_kv_shard_est;
            if (alias_engram_cand) {
                tot += @max(cand_idx_bytes_est, engram_total_est) - cand_idx_bytes_est + 256;
            } else {
                tot += engram_total_est + 768; // engram_emb + engram_kv + engram_kv_shard
            }
        }
        if (quant_mode == .fitq2) {
            if (tp_world == 4 and !is_metal and fitq2BytesEnabled()) {
                const per_layer = n_heads_loc * mc.head_dim * mc.q_lora_rank +
                    o_tot_loc * (o_grp_in_sz + h) + (o_groups_loc + 2) * 512;
                tot += per_layer * mc.num_hidden_layers;
            }
            tot += fitq2_experts.Forward.scratchBytes(m, @intCast(tk), @intCast(h), @intCast(inter_loc));
            tot += denseFitq2ScratchBytes(m, @intCast(@max(max_k, o_grp_in)));
            if (!is_metal) tot += 12 * 1024 * 1024 + 256; // dense FITQ2 two-pass decoded int8 weight buffer
            if (has_engram) tot += denseFitq2ScratchBytes(m, mc.engram_head_dim * mc.engram_n_heads * (@max(mc.engram_max_ngram_size, 2) - 1));
        }
        tot += estimateSpanScratchBytes(mc, rcfg.max_chunk, rcfg.prefill_span);
        return tot + 4 * 1024 * 1024;
    }

    pub fn spanSubBytes(row_count: usize, row_bytes: usize) usize {
        return std.mem.alignForward(usize, row_count * row_bytes, 256);
    }

    pub fn estimateSpanScratchBytes(mc: *const model_config.ModelConfig, max_chunk: u32, prefill_span: u32) usize {
        if (prefill_span < 2 or max_chunk == 0) return 0;
        const span: usize = prefill_span;
        const m: usize = max_chunk;
        const h: usize = mc.hidden_size;
        const hc: usize = @max(mc.hc_count, 4);
        const tk: usize = @max(mc.num_experts_per_tok, 6);
        const per_sub: usize =
            (m * hc * h * @sizeOf(f32) + 255) +
            (m * mhc_gates_cols * @sizeOf(f32) + 255) +
            (m * mhc_gates_cols * @sizeOf(f32) + 255) +
            (m * tk * @sizeOf(i32) + 255) +
            (m * tk * @sizeOf(f32) + 255) +
            (m * @sizeOf(u32) + 255);
        return span * per_sub + 1024;
    }

    pub fn spanCap(self: *const Runner) u32 {
        return self.ranks[0].span_cap;
    }

    pub fn canSpanPrefill(self: *const Runner) bool {
        return self.ranks.len > 0 and self.ranks[0].span_cap >= 2;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        w: *weights_mod.DeepSeek41Weights,
        rcfg: RunnerConfig,
    ) !Runner {
        return initEx(allocator, io, device, null, &.{0}, q, sig, hsaco_dir, mem_kind, &.{w}, rcfg);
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
        w_ranks: []const *weights_mod.DeepSeek41Weights,
        rcfg: RunnerConfig,
    ) !Runner {
        if (dev_indices.len == 0 or dev_indices.len != w_ranks.len or dev_indices.len > abi.HIX2_TP_MAX_WORLD) {
            return error.UnsupportedTpWorld;
        }
        const backend_kind: hal.BackendKind = if (topo_opt) |tp| tp.backend else if (device.gfxTarget(dev_indices[0]) == hal.METAL_GFX_TARGET) .metal else .kfd_aql;
        const is_metal = (backend_kind == .metal);
        try validateRunnerConfigEx(&w_ranks[0].mc, rcfg.allow_no_engram, backend_kind);
        if (is_metal and dev_indices.len != 1) return error.UnsupportedTpWorld;

        const all_gfx1030 = gfx: {
            if (is_metal) break :gfx false;
            for (dev_indices) |idx| if (device.gfxTarget(idx) != hal.parseGfxTarget("gfx1030")) break :gfx false;
            break :gfx true;
        };
        const grouped_prefill = fitq2_experts.groupedPrefillEnabled(dev_indices.len, all_gfx1030);
        const greedy_order = dev_indices.len == 4 and all_gfx1030 and w_ranks[0].quant_mode == .fitq2 and
            (rcfg.kv_mode == .fp16 or rcfg.kv_mode == .hi2_8b) and !rcfg.kv_i8 and rcfg.kv_resident_tokens == 0 and
            util.env.parseBoolTrue(util.env.getSlice(util.env.Names.ds41_fitq2_greedy_order) orelse "0");
        const mc = &w_ranks[0].mc;
        const m: usize = rcfg.max_chunk;
        const h: usize = mc.hidden_size;
        const hc: usize = @max(mc.hc_count, 4);
        const tk: usize = @max(mc.num_experts_per_tok, 6);
        const inter: usize = mc.intermediate_size;
        const sh_inter: usize = sharedInterDim(mc);
        const max_comp_len = maxCompressedLen(mc, rcfg.max_seq_len);
        const eids_host: []i32 = if (w_ranks[0].has_offloaded_moe)
            try allocator.alloc(i32, m * tk + @max(@as(usize, mc.n_routed_experts), 512))
        else
            &.{};
        errdefer if (eids_host.len > 0) allocator.free(eids_host);

        const verify_cap: usize = @max(mtp_mod.MAX_DRAFT_BLOCK + 1, @as(usize, rcfg.min_verify_logits_cap));
        const res_elem_bytes: usize = 4;
        const ranks = try allocator.alloc(RankState, dev_indices.len);
        errdefer allocator.free(ranks);
        var inited_ranks: usize = 0;
        errdefer {
            for (ranks[0..inited_ranks]) |*rk| {
                rk.fitq2_bytes.deinit(allocator);
                if (rk.fitq2_stage_overlap) |stage| stage.deinit(allocator, device, rk.dev_idx);
                if (rk.host_uniq_eids.len > 0) allocator.free(rk.host_uniq_eids);
                if (rk.host_wave_wts.len > 0) allocator.free(rk.host_wave_wts);
                if (rk.host_wave_rids.len > 0) allocator.free(rk.host_wave_rids);
                if (rk.engram_arena) |*ea| ea.deinit(device);
                rk.scratch_arena.deinit(device);
                if (rk.owns_sig) device.freeSignal(rk.dev_idx, rk.sig);
                if (rk.owns_q) device.destroyQueue(rk.q);
            }
        }

        var rank_dspark_taps_va: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var max_engram_cols: usize = 0;
        var tp_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
        for (dev_indices, w_ranks, 0..) |dev_i, w_r, ri| {
            const owns_q = (ri > 0 or q0_opt == null);
            const q = if (!owns_q) q0_opt.? else try device.createQueue(dev_i, .normal);
            errdefer if (owns_q) device.destroyQueue(q);

            const owns_sig = (ri > 0 or sig0_opt == null);
            var sig_val: hal.Signal = undefined;
            if (owns_sig) sig_val = try device.allocSignal(dev_i);
            errdefer if (owns_sig) device.freeSignal(dev_i, sig_val);

            const k = try Ds41Kernels.load(allocator, io, device, dev_i, hsaco_dir, is_metal, w_r.quant_mode, grouped_prefill, greedy_order);
            var rk_mk_opt: ?mtp_mod.MtpKernels = null;
            var rk_remap_i32_k: ?hal.KernelDesc = null;
            var rk_engram_dequant_k: ?hal.KernelDesc = null;
            var rk_engram_gate_k: ?hal.KernelDesc = null;
            var rk_engram_copy_k: ?hal.KernelDesc = null;
            var rk_dspark_concat_taps_k: ?hal.KernelDesc = null;
            const need_dspark_taps = (w_r.mtp != null);
            if ((is_metal and (w_r.mc.quant_format.isMxfp() or w_r.mc.quant_format.isTrellisMx())) or w_r.has_offloaded_moe or w_r.engram != null or need_dspark_taps) {
                rk_mk_opt = try mtp_mod.MtpKernels.load(allocator, io, device, dev_i, hsaco_dir);
                if (w_r.has_offloaded_moe or w_r.engram != null or need_dspark_taps) {
                    const em_mod = try device.loadHsacoFile(allocator, io, dev_i, hsaco_dir, "dsv41_engram_mtp.hsaco");
                    if (w_r.has_offloaded_moe) {
                        rk_remap_i32_k = device.getKernel(em_mod, "hix2_ds41_remap_i32") catch null;
                    }
                    if (w_r.engram != null) {
                        rk_engram_dequant_k = try device.getKernel(em_mod, "hix2_ds41_engram_dequant_f8_to_f16");
                        rk_engram_gate_k = try device.getKernel(em_mod, "hix2_ds41_engram_gate_add");
                        if (!is_metal) {
                            const common_mod = device.loadHsacoFile(allocator, io, dev_i, hsaco_dir, "common_ops.hsaco") catch null;
                            if (common_mod) |cm| rk_engram_copy_k = device.getKernel(cm, "hix2_copy_bytes_u32") catch null;
                        }
                    }
                    if (need_dspark_taps) {
                        rk_dspark_concat_taps_k = try device.getKernel(em_mod, "hix2_ds41_dspark_concat_taps");
                    }
                }
            }
            var engram_fitq_k: u32 = 0;
            var needs_fitq2_experts = false;
            for (w_r.layers) |layer| {
                needs_fitq2_experts = needs_fitq2_experts or layer.experts == .fitq2;
                if (layer.engram) |el| {
                    if (el.wkv == .fitq2) engram_fitq_k = @max(engram_fitq_k, el.wkv.fitq2.desc.k_cols);
                }
            }
            const dense_fitq_k: u32 = denseFitq2MaxK(w_r);
            const fitq2_kernels: ?fitq_loader_common.Fitq2Kernels = if (needs_fitq2_experts or engram_fitq_k > 0 or dense_fitq_k > 0)
                try fitq_loader_common.Fitq2Kernels.load(allocator, io, device, dev_i, hsaco_dir)
            else
                null;
            const fitq2_decode_enabled = if (w_r.fitq2_pager) |pager|
                fitq2_experts.decodeStageEnabled() and pager.idlePrefillBank() != null
            else
                false;
            const decode_stage_bytes = if (fitq2_decode_enabled) fitq2_experts.DecodeStage.scratchBytes(w_r.tp_plan.n_experts_local, w_r.layers.len) else 0;
            const rk_spec = if (is_metal) arch_spec.specFor(.gfx1030) else arch_spec.specForGfxTarget(device.gfxTarget(dev_i));
            const is_vulkan = (device.gfxTarget(dev_i) == hal.VULKAN_GFX_TARGET);
            const cand_idx_cap_u32: u32 = if (!is_metal and w_r.mc.candidate_source_layer_id >= 0 and w_r.mc.candidate_topk_blocks > 0 and w_r.mc.candidate_block_size > 0)
                @intCast(@min(max_comp_len, @as(usize, w_r.mc.candidate_topk_blocks) * @as(usize, w_r.mc.candidate_block_size)))
            else
                0;
            const use_i8_idx_val = (!is_metal and !is_vulkan and util.env.getDsv41I8IdxMode() != .off and (util.env.getDsv41I8IdxMode() == .on or rk_spec.has_dot4_i8) and k.indexer_quant_i8 != null and (k.indexer_score_i8_bm64 != null or k.indexer_score_i8_bm32_bn64_h4 != null));
            const cand_mask_compact_only = use_i8_idx_val and
                cand_idx_cap_u32 > 0 and
                k.indexer_topk_radix != null and
                k.indexer_score_i8_compact != null;
            const cand_mask_bytes = if (!rcfg.allow_tail_borrow and cand_mask_compact_only)
                0
            else
                candMaskAllocBytes(
                    is_metal,
                    cand_mask_compact_only,
                    rcfg.max_seq_len,
                    m,
                    max_comp_len,
                );
            const scratch_bytes = estimateScratchBytesForInit(
                &w_r.mc,
                rcfg,
                @intCast(w_ranks.len),
                @intCast(ri),
                is_metal,
                w_r.engram != null,
                w_r.mtp != null,
                w_r.quant_mode,
                cand_mask_bytes,
            ) + decode_stage_bytes;
            const plan_r = w_r.tp_plan;
            const n_heads_loc: usize = plan_r.n_heads_local;
            const o_groups_loc: usize = plan_r.o_groups_local;
            const o_tot_loc: usize = o_groups_loc * w_r.mc.o_lora_rank;
            const inter_loc: usize = plan_r.moe_inter_local;
            const sh_inter_loc: usize = plan_r.shared_inter_local;
            const need_i8_act = (w_r.quant_mode == .hi2_v6 or w_r.quant_mode == .trellismx);
            const max_k_act: usize = @max(h, @max(mc.q_lora_rank, @max(o_tot_loc, @max(inter_loc, sh_inter_loc))));
            const nax_k: usize = @max(h, @max(mc.q_lora_rank, @max(ds41_cfg.oTotalRank(mc), @max(inter, sh_inter))));
            const gate_buf_bytes: usize = @max(m * tk * inter_loc, m * 2 * sh_inter_loc) * 2;
            const up_buf_bytes: usize = @max(m * tk * inter_loc, m * sh_inter_loc) * 2;

            var arena = try VramArena.init(device, dev_i, scratch_bytes, mem_kind);
            errdefer arena.deinit(device);
            const fitq2_expert_forward = if (needs_fitq2_experts)
                try fitq2_experts.Forward.init(&arena, fitq2_kernels.?, @intCast(m), @intCast(tk), @intCast(h), @intCast(inter_loc))
            else
                null;
            const fitq2_decode_stage = if (fitq2_decode_enabled)
                try fitq2_experts.DecodeStage.init(allocator, io, device, dev_i, hsaco_dir, &arena, plan_r.n_experts_local, w_r.layers.len)
            else
                null;
            const fitq2_stage_overlap = if (fitq2_decode_enabled and fitq2_experts.overlapStageEnabled())
                try fitq2_experts.DecodeStageOverlap.initForRunner(allocator, device, dev_i, w_r.layers.len, try fitq2_experts.DecodeCopyPolicy.choose(
                    w_ranks.len,
                    backend_kind,
                    device.gfxTarget(dev_i) == hal.parseGfxTarget("gfx1030"),
                    util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_MASK_COPY") orelse "0"),
                    util.env.getSlice("HIX2_DS41_FITQ2_COPY_CUS") orelse "0",
                ))
            else
                null;
            errdefer if (fitq2_stage_overlap) |stage| stage.deinit(allocator, device, dev_i);
            const fitq2_tp_bytes: u64 = if (!is_metal and dense_fitq_k > 0 and fitq2_kernels.?.has_twopass) 12 * 1024 * 1024 else 0;
            const fitq2_tp_va: u64 = if (fitq2_tp_bytes > 0) (try arena.alloc(@intCast(fitq2_tp_bytes), 256)).va else 0;
            const dense_fitq2: @FieldType(RankState, "dense_fitq2") = if (dense_fitq_k > 0) .{
                .kernels = fitq2_kernels.?,
                .scratch = try fitq2_projection.Scratch.alloc(&arena, @intCast(m), dense_fitq_k),
                .twopass_va = fitq2_tp_va,
                .twopass_bytes = fitq2_tp_bytes,
            } else null;

            var fitq2_bytes: std.AutoHashMapUnmanaged(u64, u64) = .empty;
            errdefer fitq2_bytes.deinit(allocator);
            if (w_ranks.len == 4 and !is_metal and w_r.quant_mode == .fitq2 and dense_fitq2 != null and fitq2BytesEnabled()) {
                const expand = struct {
                    fn cache(map: *std.AutoHashMapUnmanaged(u64, u64), alloc: std.mem.Allocator, a: *VramArena, dev: hal.DeviceHAL, queue: hal.QueueHandle, sig: *hal.Signal, kernels: *const fitq_loader_common.Fitq2Kernels, mat: weights_mod.Ds41Mat) !void {
                        if (mat != .fitq2) return;
                        const va = try mat.fitq2.expand(dev, queue, sig, a, kernels);
                        if (va != 0) try map.put(alloc, mat.fitq2.desc_va, va);
                    }
                }.cache;
                const ready_sig = if (owns_sig) &sig_val else sig0_opt.?;
                for (w_r.layers) |*layer| {
                    for ([_]weights_mod.Ds41Mat{ layer.wq_b, layer.wo_b }) |mat|
                        try expand(&fitq2_bytes, allocator, &arena, device, q, ready_sig, &dense_fitq2.?.kernels, mat);
                    for (layer.wo_a_groups) |mat|
                        try expand(&fitq2_bytes, allocator, &arena, device, q, ready_sig, &dense_fitq2.?.kernels, mat);
                }
                std.debug.print("[fitq2-bytes] rank={d} projections={d}\n", .{ ri, fitq2_bytes.count() });
                if (fitq2_bytes.count() == 0) return error.MissingFitq2Kernels;
            }
            const ids_s = try arena.alloc(m * 4, 256);
            const span_cap_u32: u32 = if (!is_metal and rcfg.prefill_span >= 2) rcfg.prefill_span else 0;
            const span_cap_n: usize = span_cap_u32;
            const gates_alloc_rows: usize = computeSelAllocRows(m, w_ranks.len);
            const span_sub_res_bytes: usize = if (span_cap_n >= 2) spanSubBytes(m, hc * h * res_elem_bytes) else 0;
            const span_sub_gates_bytes: usize = if (span_cap_n >= 2) spanSubBytes(gates_alloc_rows, mhc_gates_cols * @sizeOf(f32)) else 0;
            const span_sub_eids_bytes: usize = if (span_cap_n >= 2) spanSubBytes(m, tk * @sizeOf(i32)) else 0;
            const span_sub_eweights_bytes: usize = if (span_cap_n >= 2) spanSubBytes(m, tk * @sizeOf(f32)) else 0;
            const span_res_va: u64 = if (span_cap_n >= 2) (try arena.alloc(span_cap_n * span_sub_res_bytes, 256)).va else 0;
            const span_gates_va: u64 = if (span_cap_n >= 2) (try arena.alloc(span_cap_n * span_sub_gates_bytes, 256)).va else 0;
            const span_prev_gates_va: u64 = if (span_cap_n >= 2) (try arena.alloc(span_cap_n * span_sub_gates_bytes, 256)).va else 0;
            // Alias slot 0 of the spanned buffers as the single-chunk scratch (saves ~160 MiB/GPU).
            const res_va: u64 = if (span_cap_n >= 2) span_res_va else (try arena.alloc(m * hc * h * res_elem_bytes, 256)).va;
            const mhc_gates_shard_rows: usize = if (!is_metal and w_ranks.len > 1) computeIdxSelShardRows(m, w_ranks.len) else 0;
            const gates_va: u64 = if (span_cap_n >= 2) span_gates_va else (try arena.alloc(gates_alloc_rows * mhc_gates_cols * 4, 256)).va;
            const prev_gates_va: u64 = if (span_cap_n >= 2) span_prev_gates_va else (try arena.alloc(gates_alloc_rows * mhc_gates_cols * 4, 256)).va;
            const mhc_gates_shard_va: u64 = if (mhc_gates_shard_rows > 0) (try arena.alloc(mhc_gates_shard_rows * mhc_gates_cols * 4, 256)).va else 0;
            const mhc_part_va = (try arena.alloc(m * 64 * 25 * 4, 256)).va;
            const router_sc_va = (try arena.alloc(m * mc.n_routed_experts * 4, 256)).va;
            const router_ch_va = (try arena.alloc(m * mc.n_routed_experts * 4, 256)).va;
            const router_x_i8_va: u64 = if (!is_metal) (try arena.alloc(m * h, 256)).va else 0;
            const router_x_sc_va: u64 = if (!is_metal) (try arena.alloc(m * 4, 256)).va else 0;
            const layer_in_va = (try arena.alloc(m * h * res_elem_bytes, 256)).va;
            const norm_out_va = (try arena.alloc(m * h * 2, 256)).va;
            const o_grp_in: usize = (n_heads_loc * mc.head_dim) / @max(o_groups_loc, 1);
            const x_i8_elems: usize = @max(tk * max_k_act, @max(o_groups_loc, 1) * o_grp_in);
            const x_sc_slots: usize = @max(tk, @max(o_groups_loc, 1));
            const w_i8_pf_bytes: usize = if (is_metal)
                @max(@as(usize, rcfg.nax_row_chunk) * nax_k, o_tot_loc * o_grp_in)
            else
                2048 * nax_k;
            const x_i8_va: u64 = if (need_i8_act) (try arena.alloc(m * x_i8_elems, 256)).va else 0;
            const x_sc_va: u64 = if (need_i8_act) (try arena.alloc(m * x_sc_slots * 4, 256)).va else 0;
            const x_i8_alt_va: u64 = if (need_i8_act) (try arena.alloc(m * @max(mc.q_lora_rank, @max(inter_loc, std.mem.alignForward(usize, sh_inter_loc, 64))), 256)).va else 0;
            const x_sc_alt_va: u64 = if (need_i8_act) (try arena.alloc(m * 4, 256)).va else 0;
            const w_i8_pf_va: u64 = if (is_metal or w_r.quant_mode == .hi2_v6) (try arena.alloc(w_i8_pf_bytes, 256)).va else 0;
            const use_w4a4_alloc = (!is_metal and need_i8_act and util.env.getW4A4Prefill());
            const w4_g_a: usize = (nax_k + 31) / 32;
            const w4a4_aq_va: u64 = if (use_w4a4_alloc) (try arena.alloc(m * (nax_k / 2), 256)).va else 0;
            const w4a4_sa_va: u64 = if (use_w4a4_alloc) (try arena.alloc(m * w4_g_a * 4, 256)).va else 0;
            const w4a4_zp_va: u64 = if (use_w4a4_alloc) (try arena.alloc(m * w4_g_a * 4, 256)).va else 0;
            const w4a4_wq_va: u64 = if (use_w4a4_alloc) (try arena.alloc(2048 * (nax_k / 2), 256)).va else 0;
            const w4a4_ws_va: u64 = if (use_w4a4_alloc) (try arena.alloc(2048 * w4_g_a * 2, 256)).va else 0;
            const w4a4_sumq_va: u64 = if (use_w4a4_alloc) (try arena.alloc(2048 * w4_g_a * 2, 256)).va else 0;
            var trellis_lut_e2m1_va: u64 = 0;
            var trellis_lut_e4m3_va: u64 = 0;
            if (w_r.quant_mode == .trellismx) {
                const luts = trellismx_mod.buildTrellisMxLuts();
                trellis_lut_e2m1_va = (try arena.allocUpload(device, luts.e2m1CombinedBytes(), 256)).va;
                trellis_lut_e4m3_va = (try arena.allocUpload(device, &luts.e4m3_u8, 256)).va;
            }
            const qr_va = (try arena.alloc(m * mc.q_lora_rank * 2, 256)).va;
            const q_va = (try arena.alloc(m * n_heads_loc * mc.head_dim * 2, 256)).va;
            const kv_va = (try arena.alloc(m * mc.head_dim * 2, 256)).va;
            const q_idx_elems: usize = @max(@as(usize, mc.indexer_n_heads) * mc.indexer_head_dim, o_grp_in);
            const q_idx_va = (try arena.alloc(m * q_idx_elems * 2, 256)).va;
            const q_idx_i8_va: u64 = if (!is_metal) (try arena.alloc(m * @as(usize, mc.indexer_n_heads) * @as(usize, mc.indexer_head_dim), 256)).va else 0;
            const q_idx_sc_va: u64 = if (!is_metal) (try arena.alloc(m * @as(usize, mc.indexer_n_heads) * 4, 256)).va else 0;
            const w_idx_va = (try arena.alloc(m * mc.indexer_n_heads * 2, 256)).va;
            const rk_live_cus: u32 = if (is_metal) rk_spec.default_cus else @max(@as(u32, 1), device.simdCount(dev_i) / @max(rk_spec.simds_per_cu, 1));
            const rk_idx_sub_chunk = resolveIndexerSubChunk(rk_spec, &w_r.mc, rcfg.max_seq_len, rcfg.max_chunk);
            const idx_sub_m: usize = @min(m, rk_idx_sub_chunk);
            const crs_scratch: usize = if (is_metal and w_ranks.len == 1 and mc.candidate_source_layer_id >= 0 and mc.candidate_topk_blocks > 0 and mc.candidate_topk_blocks <= 2048 and mc.candidate_block_size > 0)
                @as(usize, mc.candidate_topk_blocks) * @as(usize, mc.candidate_block_size)
            else
                0;
            const scores_elems: usize = @max(idx_sub_m * max_comp_len, @min(m, 8) * crs_scratch);
            const scores_va = (try arena.alloc(scores_elems * 4, 256)).va;
            const cand_mask_va: u64 = if (cand_mask_bytes > 0) (try arena.alloc(cand_mask_bytes, 256)).va else 0;
            const alias_engram_cand = canAliasEngramAndCand(&w_r.mc, w_r.engram != null, rcfg.allow_tail_borrow, cand_idx_cap_u32);
            const cand_idx_bytes: usize = if (cand_idx_cap_u32 > 0) std.mem.alignForward(usize, m * @as(usize, cand_idx_cap_u32) * 4, 256) else 0;
            var cand_idx_va: u64 = if (cand_idx_cap_u32 > 0 and !alias_engram_cand) (try arena.alloc(cand_idx_bytes, 256)).va else 0;
            const cand_cnt_va: u64 = if (cand_idx_cap_u32 > 0) (try arena.alloc(m * 4, 256)).va else 0;
            const sel_alloc_rows: usize = computeSelAllocRows(m, w_ranks.len);
            const idx_sel_shard_rows: usize = if (!is_metal and w_ranks.len > 1) computeIdxSelShardRows(m, w_ranks.len) else 0;
            const idx_sel_shard_va: u64 = if (idx_sel_shard_rows > 0) (try arena.alloc(idx_sel_shard_rows * mc.indexer_budget * 4, 256)).va else 0;
            const n_sel_slots: usize = activeIndexSourceSlots(&w_r.mc);
            var selected_slots: [16]u64 = @splat(0);
            for (selected_slots[0..n_sel_slots]) |*slot| {
                slot.* = (try arena.alloc(sel_alloc_rows * mc.indexer_budget * 4, 256)).va;
            }
            const o_va = (try arena.alloc(m * n_heads_loc * mc.head_dim * 2, 256)).va;
            const mla_max_sk = estimateMlaSplitKMax(n_heads_loc, is_metal);
            const mla_part_m: usize = @max(@as(usize, 8), mtp_mod.MAX_DRAFT_BLOCK + 1);
            const mla_part_o_va: u64 = (try arena.alloc(mla_max_sk * mla_part_m * n_heads_loc * mc.head_dim * 4, 256)).va;
            const mla_part_lse_va: u64 = (try arena.alloc(mla_max_sk * mla_part_m * n_heads_loc * 8, 256)).va;
            const mat_kv_va: u64 = if (!is_metal and w_ranks.len == 4 and mc.head_dim == 512)
                (try arena.alloc(8 * 512 * 512 * 2, 256)).va
            else
                0;
            const grouped_va = (try arena.alloc(m * o_tot_loc * 2, 256)).va;
            const delta_va = (try arena.alloc(m * h * 2, 256)).va;
            const comp_kv_tmp_va = (try arena.alloc(m * mc.head_dim * 2, 256)).va;
            const comp_kv_stage_va: u64 = (try arena.alloc(m * mc.head_dim * 2, 256)).va;
            const comp_gate_tmp_va = (try arena.alloc(m * mc.head_dim * 2, 256)).va;
            const span_eids_s: VramSlice = if (span_cap_n >= 2) try arena.alloc(span_cap_n * span_sub_eids_bytes, 256) else .{ .va = 0, .offset = 0, .size = 0 };
            const span_eweights_s: VramSlice = if (span_cap_n >= 2) try arena.alloc(span_cap_n * span_sub_eweights_bytes, 256) else .{ .va = 0, .offset = 0, .size = 0 };
            const eids_s: VramSlice = if (span_cap_n >= 2) .{ .va = span_eids_s.va, .offset = span_eids_s.offset, .size = m * tk * 4 } else try arena.alloc(m * tk * 4, 256);
            const eweights_s: VramSlice = if (span_cap_n >= 2) .{ .va = span_eweights_s.va, .offset = span_eweights_s.offset, .size = m * tk * 4 } else try arena.alloc(m * tk * 4, 256);
            const wave_eids_va = (try arena.alloc(m * tk * 4, 256)).va;
            const wave_eweights_va = (try arena.alloc(m * tk * 4, 256)).va;
            const max_moe_blocks: usize = @max(@as(usize, 512), (m * tk + 512 * 32 + 3) / 4 + 64);
            const moe_act_eids_va = (try arena.alloc(max_moe_blocks * 4, 256)).va;
            const moe_act_offs_va = (try arena.alloc(512 * 8, 256)).va;
            const moe_sorted_pairs_va = (try arena.alloc((m * tk + 512 * 32) * 4, 256)).va;
            const moe_num_pad_va = (try arena.alloc(64, 64)).va;
            const max_moe_chunks: usize = @max(@as(usize, mc.n_routed_experts), 512) + (m * tk) / 64 + 64;
            const moe_chunks_va = (try arena.alloc(max_moe_chunks * 4, 256)).va;
            const moe_slot_map_s = try arena.alloc(@max(@as(usize, mc.n_routed_experts), 512) * 4, 256);
            const ne_l: usize = @max(@as(usize, mc.n_routed_experts), 1);
            const max_pairs = m * tk;
            const moe_sorted_ids_va = (try arena.alloc((max_pairs + ne_l * 64 + 64) * 4, 256)).va;
            const moe_expert_ids_va = (try arena.alloc((max_pairs + ne_l + 64) * 4, 256)).va;
            const moe_n_pad_va = (try arena.alloc(64, 64)).va;
            const moe_cta_info_va = (try arena.alloc((max_pairs + ne_l + 64) * @sizeOf(abi.Hix2MoeCtaInfo), 256)).va;
            const moe_n_cta_va = (try arena.alloc(64, 64)).va;
            const moe_groups_va = (try arena.alloc((if (rcfg.min_verify_logits_cap == 24) @as(usize, 144) else 128) * @sizeOf(abi.Hix2MoeUniqueGroup), 256)).va;
            const moe_num_uniq_va = (try arena.alloc(64, 64)).va;
            const gate_buf_va = (try arena.alloc(gate_buf_bytes, 256)).va;
            const up_buf_va = (try arena.alloc(up_buf_bytes, 256)).va;
            const routed_out_va = (try arena.alloc(m * tk * h * 2, 256)).va;
            const shared_out_va = (try arena.alloc(m * h * 2, 256)).va;
            const head_vocab_loc: usize = w_r.tp_plan.head_vocab_local;
            const hidden_last_va = (try arena.alloc(verify_cap * h * 2, 256)).va;
            const logits_s: VramSlice = if (head_vocab_loc > 0) try arena.alloc(verify_cap * head_vocab_loc * 4, 256) else .{ .va = 0, .offset = 0, .size = 0 };
            const argmax_val_s: VramSlice = if (head_vocab_loc > 0) try arena.alloc(verify_cap * 4 + 64, 64) else .{ .va = 0, .offset = 0, .size = 0 };
            const next_tok_s = try arena.alloc(verify_cap * 4 + 64, 64);
            const mega_am_bytes: usize = @as(usize, megakernel.MEGA_MAX_M) * @as(usize, megakernel.MEGA_MAX_CTAS) * 4;
            const mega_argmax_val_va: u64 = if (!is_metal) (try arena.alloc(mega_am_bytes, 256)).va else 0;
            const mega_argmax_idx_va: u64 = if (!is_metal) (try arena.alloc(mega_am_bytes, 256)).va else 0;

            if (w_r.mtp) |*mw| {
                rank_dspark_taps_va[ri] = (try arena.alloc(m * mw.n_taps * h * 4, 256)).va;
            }

            var engram_arena: ?VramArena = null;
            errdefer if (engram_arena) |*ea| ea.deinit(device);
            const engram_buf_count: usize = if (!is_metal and span_cap_n > 2) @min(span_cap_n, max_engram_span_bufs) else 2;
            var engram_raw_q_s: [max_engram_span_bufs][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 }));
            var engram_raw_sc_s: [max_engram_span_bufs][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 }));
            var engram_emb_va: u64 = 0;
            var engram_emb_size: usize = 0;
            var engram_kv_va: u64 = 0;
            var engram_kv_shard_va: u64 = 0;
            var engram_fitq2: @FieldType(RankState, "engram_fitq2") = null;
            if (w_r.engram) |*er| {
                var stage_bytes: usize = 4096;
                var max_wkv_k: usize = 0;
                var max_cols: usize = 1;
                for (0..er.layout.n_layers) |es| {
                    const tbl = er.nvme.tables[es].?;
                    const n_cols = er.layout.layers[es].n_hash_cols;
                    max_cols = @max(max_cols, n_cols);
                    if (tbl.packed_rows == null) max_wkv_k = @max(max_wkv_k, n_cols * tbl.projectionRowWidth());
                    stage_bytes += (m * n_cols * tbl.projectionRowBytes() + m * n_cols * tbl.n_scales + 1024) * engram_buf_count;
                }
                max_engram_cols = @max(max_engram_cols, max_cols);
                const stage_kind: hal.MemKind = if (is_metal) .host_gpu_cached else .host_pinned;
                var ea = try VramArena.init(device, dev_i, stage_bytes, stage_kind);
                errdefer ea.deinit(device);
                for (0..engram_buf_count) |bi| {
                    for (0..er.layout.n_layers) |es| {
                        const tbl = er.nvme.tables[es].?;
                        const n_cols = er.layout.layers[es].n_hash_cols;
                        engram_raw_q_s[bi][es] = try ea.alloc(m * n_cols * tbl.projectionRowBytes(), 256);
                        engram_raw_sc_s[bi][es] = try ea.alloc(m * n_cols * tbl.n_scales, 256);
                    }
                }
                const emb_b: usize = if (max_wkv_k > 0) std.mem.alignForward(usize, m * max_wkv_k * 2, 256) else 0;
                const kv_b: usize = std.mem.alignForward(usize, m * (hc + 1) * h * 2, 256);
                const kv_sh_b: usize = if (w_ranks.len > 1) std.mem.alignForward(usize, m * (((hc + 1) * h) / w_ranks.len + 32) * 2, 256) else 0;
                if (alias_engram_cand) {
                    const cand_src: usize = @intCast(w_r.mc.candidate_source_layer_id);
                    for (w_r.layers, 0..) |lay, li| {
                        std.debug.assert(lay.engram == null or li < cand_src);
                    }
                    const shared = try arena.alloc(@max(cand_idx_bytes, emb_b + kv_b + kv_sh_b), 256);
                    cand_idx_va = shared.va;
                    if (emb_b > 0) {
                        engram_emb_va = shared.va;
                        engram_emb_size = emb_b;
                    }
                    engram_kv_va = shared.va + emb_b;
                    if (kv_sh_b > 0) {
                        engram_kv_shard_va = shared.va + emb_b + kv_b;
                    }
                } else {
                    if (emb_b > 0) {
                        const emb_sl = try arena.alloc(emb_b, 256);
                        engram_emb_va = emb_sl.va;
                        engram_emb_size = emb_sl.size;
                    }
                    engram_kv_va = (try arena.alloc(kv_b, 256)).va;
                    if (kv_sh_b > 0) {
                        engram_kv_shard_va = (try arena.alloc(kv_sh_b, 256)).va;
                    }
                }
                if (engram_fitq_k > 0) {
                    engram_fitq2 = .{
                        .kernels = fitq2_kernels.?,
                        .scratch = try fitq2_projection.Scratch.alloc(&arena, @intCast(m), engram_fitq_k),
                    };
                }
                engram_arena = ea;
            }

            const max_p = m * tk;
            const span_ids_s: VramSlice = if (span_cap_n >= 2) try arena.alloc(span_cap_n * m * @sizeOf(u32), 256) else .{ .va = 0, .offset = 0, .size = 0 };
            const rk_wave_rids = try allocator.alloc(u32, max_p);
            errdefer allocator.free(rk_wave_rids);
            const rk_wave_wts = try allocator.alloc(f32, max_p);
            errdefer allocator.free(rk_wave_wts);
            const rk_uniq_eids = try allocator.alloc(u32, max_p);
            errdefer allocator.free(rk_uniq_eids);

            const fam = if (is_metal) arch_spec.ArchFamily.rdna2 else arch_spec.specForGfxTarget(device.gfxTarget(dev_i)).family;
            ranks[ri] = .{
                .rank = @intCast(ri),
                .dev_idx = dev_i,
                .is_rdna2 = (!is_metal and !is_vulkan and fam == .rdna2),
                .is_rdna3 = (!is_metal and !is_vulkan and (fam == .rdna3 or fam == .rdna4)),
                .owns_q = owns_q,
                .q = q,
                .sig = sig_val,
                .owns_sig = owns_sig,
                .sig_ptr = undefined,
                .w = w_r,
                .k = k,
                .remap_i32_k = rk_remap_i32_k,
                .mk_opt = rk_mk_opt,
                .engram_dequant_k = rk_engram_dequant_k,
                .engram_gate_k = rk_engram_gate_k,
                .engram_copy_k = rk_engram_copy_k,
                .engram_fitq2 = engram_fitq2,
                .fitq2_expert_forward = fitq2_expert_forward,
                .fitq2_decode_stage = fitq2_decode_stage,
                .fitq2_stage_overlap = fitq2_stage_overlap,
                .dense_fitq2 = dense_fitq2,
                .fitq2_bytes = fitq2_bytes,
                .dspark_concat_taps_k = rk_dspark_concat_taps_k,
                .engram_arena = engram_arena,
                .engram_buf_count = @intCast(engram_buf_count),
                .engram_raw_q_s = engram_raw_q_s,
                .engram_raw_sc_s = engram_raw_sc_s,
                .engram_emb_va = engram_emb_va,
                .engram_emb_size = engram_emb_size,
                .engram_kv_va = engram_kv_va,
                .engram_kv_shard_va = engram_kv_shard_va,
                .arch_spec_v = rk_spec,
                .live_cus = rk_live_cus,
                .mla_max_split_k = @intCast(mla_max_sk),
                .idx_sub_chunk = rk_idx_sub_chunk,
                .scores_cap_floats = idx_sub_m * max_comp_len,
                .cand_idx_cap = cand_idx_cap_u32,
                .use_i8_idx = use_i8_idx_val,
                .cand_mask_compact_only = cand_mask_compact_only,
                .scratch_arena = arena,
                .ids_s = ids_s,
                .res_va = res_va,
                .gates_va = gates_va,
                .prev_gates_va = prev_gates_va,
                .mhc_gates_shard_va = mhc_gates_shard_va,
                .mhc_part_va = mhc_part_va,
                .router_sc_va = router_sc_va,
                .router_ch_va = router_ch_va,
                .router_x_i8_va = router_x_i8_va,
                .router_x_sc_va = router_x_sc_va,
                .layer_in_va = layer_in_va,
                .norm_out_va = norm_out_va,
                .x_i8_va = x_i8_va,
                .x_sc_va = x_sc_va,
                .x_i8_alt_va = x_i8_alt_va,
                .x_sc_alt_va = x_sc_alt_va,
                .w_i8_pf_va = w_i8_pf_va,
                .w4a4_aq_va = w4a4_aq_va,
                .w4a4_sa_va = w4a4_sa_va,
                .w4a4_zp_va = w4a4_zp_va,
                .w4a4_wq_va = w4a4_wq_va,
                .w4a4_ws_va = w4a4_ws_va,
                .w4a4_sumq_va = w4a4_sumq_va,
                .qr_va = qr_va,
                .q_va = q_va,
                .kv_va = kv_va,
                .q_idx_va = q_idx_va,
                .q_idx_i8_va = q_idx_i8_va,
                .trellis_lut_e2m1_va = trellis_lut_e2m1_va,
                .trellis_lut_e4m3_va = trellis_lut_e4m3_va,
                .span_cap = span_cap_u32,
                .span_ids_s = span_ids_s,
                .span_res_va = span_res_va,
                .span_gates_va = span_gates_va,
                .span_prev_gates_va = span_prev_gates_va,
                .span_eids_s = span_eids_s,
                .span_eweights_s = span_eweights_s,
                .span_sub_res_bytes = span_sub_res_bytes,
                .span_sub_gates_bytes = span_sub_gates_bytes,
                .span_sub_eids_bytes = span_sub_eids_bytes,
                .span_sub_eweights_bytes = span_sub_eweights_bytes,
                .q_idx_sc_va = q_idx_sc_va,
                .w_idx_va = w_idx_va,
                .scores_va = scores_va,
                .cand_mask_va = cand_mask_va,
                .cand_idx_va = cand_idx_va,
                .cand_cnt_va = cand_cnt_va,
                .idx_sel_shard_va = idx_sel_shard_va,
                .selected_slots = selected_slots,
                .o_va = o_va,
                .mla_part_o_va = mla_part_o_va,
                .mla_part_lse_va = mla_part_lse_va,
                .mat_kv_va = mat_kv_va,
                .grouped_va = grouped_va,
                .delta_va = delta_va,
                .comp_kv_tmp_va = comp_kv_tmp_va,
                .comp_kv_stage_va = comp_kv_stage_va,
                .comp_gate_tmp_va = comp_gate_tmp_va,
                .eids_s = eids_s,
                .eweights_s = eweights_s,
                .eids_offset = eids_s.offset,
                .eids_va = eids_s.va,
                .eweights_va = eweights_s.va,
                .wave_eids_va = wave_eids_va,
                .wave_eweights_va = wave_eweights_va,
                .moe_act_eids_va = moe_act_eids_va,
                .moe_act_offs_va = moe_act_offs_va,
                .moe_sorted_pairs_va = moe_sorted_pairs_va,
                .moe_num_pad_va = moe_num_pad_va,
                .moe_chunks_va = moe_chunks_va,
                .moe_slot_map_s = moe_slot_map_s,
                .moe_sorted_ids_va = moe_sorted_ids_va,
                .moe_expert_ids_va = moe_expert_ids_va,
                .moe_n_pad_va = moe_n_pad_va,
                .moe_cta_info_va = moe_cta_info_va,
                .moe_n_cta_va = moe_n_cta_va,
                .moe_groups_va = moe_groups_va,
                .moe_num_uniq_va = moe_num_uniq_va,
                .gate_buf_va = gate_buf_va,
                .up_buf_va = up_buf_va,
                .routed_out_va = routed_out_va,
                .shared_out_va = shared_out_va,
                .hidden_last_va = hidden_last_va,
                .logits_s = logits_s,
                .argmax_val_s = argmax_val_s,
                .next_tok_s = next_tok_s,
                .mega_argmax_val_va = mega_argmax_val_va,
                .mega_argmax_idx_va = mega_argmax_idx_va,
                .host_wave_rids = rk_wave_rids,
                .host_wave_wts = rk_wave_wts,
                .host_uniq_eids = rk_uniq_eids,
            };
            tp_queues[ri] = q;
            inited_ranks += 1;
        }
        for (ranks) |*rk| {
            rk.sig_ptr = if (rk.owns_sig) &rk.sig else sig0_opt.?;
        }

        var tp_group: ?tp_group_mod.TpGroup = null;
        if (dev_indices.len > 1) {
            const topo = topo_opt orelse return error.MissingTopologyInfo;
            const tp_bytes = m * h * 2 + 4096;
            tp_group = try tp_group_mod.TpGroup.init(allocator, io, device, hsaco_dir, topo, mem_kind, dev_indices, tp_bytes);
        }
        errdefer if (tp_group) |*tp| tp.deinit();
        var fitq2_decode_tp_group: ?tp_group_mod.TpGroup = null;
        if (ranks[0].w.quant_mode == .fitq2 and util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_DECODE_MAILBOX") orelse "0")) {
            const current = tp_group orelse return error.UnsupportedTopology;
            if (is_metal or current.world != 4 or current.host_mailbox or current.has_asymmetric_shards or
                current.hier_group_size != 0 or current.hier_mode == .on) return error.UnsupportedTopology;
            fitq2_decode_tp_group = try tp_group_mod.TpGroup.initWithOpts(
                allocator,
                io,
                device,
                hsaco_dir,
                topo_opt orelse return error.MissingTopologyInfo,
                mem_kind,
                dev_indices,
                @max(8, @as(usize, rcfg.min_verify_logits_cap)) * h * 2 + 4096,
                .{ .p2p_mode = .off, .coded_mode = .off, .hier_mode = .off, .hier_prefill_mode = .raw, .prio_queue = false },
            );
        }
        errdefer if (fitq2_decode_tp_group) |*tp| tp.deinit();

        const max_p = m * tk;
        const host_rids = try allocator.alloc(i32, max_p);
        errdefer allocator.free(host_rids);
        const host_wts = try allocator.alloc(f32, max_p);
        errdefer allocator.free(host_wts);
        const engram_row_slot_stride: usize = if (max_engram_cols > 0) m * max_engram_cols else 0;
        const engram_row_ids_host: []u64 = if (engram_row_slot_stride > 0)
            try allocator.alloc(u64, 2 * engram_mod.MAX_ENGRAM_LAYERS * engram_row_slot_stride)
        else
            &.{};
        errdefer if (engram_row_ids_host.len > 0) allocator.free(engram_row_ids_host);

        const cli_prof_mode = prof_mod.parseProfModeEnv();
        // Keep AQL graph capture enabled under enforce_zero_eager_decode so `--profile phase`
        // profiles prefill chunks (`prof_prefill`) without triggering EagerDecodeForbidden on decode.
        const prof_phases = (!rcfg.enforce_zero_eager_decode and (cli_prof_mode == .phase or cli_prof_mode == .full)) or
            if (std.c.getenv("HIX2_DSV41_PHASE_PROF")) |raw|
                !std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")
            else
                false;
        const m1_ov: u8 = if (std.c.getenv("HIX2_DSV41_M1")) |raw| blk_ov: {
            const s = std.mem.sliceTo(raw, 0);
            if (std.mem.eql(u8, s, "sk16")) break :blk_ov 1;
            if (std.mem.eql(u8, s, "sk16_h4")) break :blk_ov 2;
            if (std.mem.eql(u8, s, "c32_h4")) break :blk_ov 3;
            break :blk_ov 0;
        } else 0;

        const prof_prefill = util.env.getDsv41PrefillProfile() or (cli_prof_mode == .phase or cli_prof_mode == .full);
        const prof_decode_from: ?u32 = if (w_ranks[0].quant_mode == .fitq2 and !is_metal and device.vtable.readSignalTs != null)
            if (util.env.getSlice("HIX2_DS41_FITQ2_DECODE_PROFILE_FROM")) |raw| std.fmt.parseInt(u32, raw, 10) catch null else null
        else
            null;
        // AmdSignal.start_ts/end_ts ticks at the 100 MHz GPU wall clock on RDNA2/3 KFD
        // (verified on gfx1030 via AMDGPU_INFO_TIMESTAMP and gpu_clock_counter), NOT
        // AMDKFD_IOC_GET_CLOCK_COUNTERS.system_clock_freq (1 GHz CLOCK_MONOTONIC).
        const prof_sys_freq: u64 = 100_000_000;
        var prof_ts_sigs: []hal.Signal = &.{};
        var prof_ts_sigs_init: usize = 0;
        var prof_ts_buckets: []u8 = &.{};
        var prof_other_rank_sigs: []hal.Signal = &.{};
        var prof_other_rank_sigs_init: usize = 0;
        errdefer {
            for (prof_other_rank_sigs[0..prof_other_rank_sigs_init], 0..) |s, i| {
                device.freeSignal(dev_indices[1 + i / prof_ts_sigs.len], s);
            }
            if (prof_other_rank_sigs.len > 0) allocator.free(prof_other_rank_sigs);
            for (prof_ts_sigs[0..prof_ts_sigs_init]) |s| device.freeSignal(dev_indices[0], s);
            if (prof_ts_sigs.len > 0) allocator.free(prof_ts_sigs);
            if (prof_ts_buckets.len > 0) allocator.free(prof_ts_buckets);
        }
        if ((prof_phases or prof_prefill or prof_decode_from != null) and !is_metal and device.vtable.readSignalTs != null) {
            const need_wait_marks = ranks.len == 4 and mc.num_hidden_layers == 40 and prof_decode_from != null and
                util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_PF_TRACE") orelse "0");
            const n_ts: usize = if (need_wait_marks) FitqTrace.prefill_with_waits else @as(usize, mc.num_hidden_layers) * PROF_BUCKET_COUNT + 24;
            device.setQueueProfiling(ranks[0].q, true);
            prof_ts_sigs = try allocator.alloc(hal.Signal, n_ts);
            for (prof_ts_sigs) |*s| {
                s.* = try device.allocSignal(dev_indices[0]);
                prof_ts_sigs_init += 1;
            }
            prof_ts_buckets = try allocator.alloc(u8, n_ts);
            if (prof_decode_from != null and ranks.len > 1) {
                prof_other_rank_sigs = try allocator.alloc(hal.Signal, n_ts * (ranks.len - 1));
                for (1..ranks.len) |ri| {
                    device.setQueueProfiling(ranks[ri].q, true);
                    for (prof_other_rank_sigs[(ri - 1) * n_ts ..][0..n_ts]) |*s| {
                        s.* = try device.allocSignal(dev_indices[ri]);
                        prof_other_rank_sigs_init += 1;
                    }
                }
            }
        }
        var prof_session: ?*prof_mod.ProfSession = null;
        errdefer if (prof_session) |ps| ps.deinit(true);
        if (cli_prof_mode == .full and !is_metal and device.vtable.setQueueKernelTrace != null) {
            prof_session = prof_mod.ProfSession.initOnDevice(allocator, device, ranks[0].q, dev_indices[0], .full) catch |err| blk_ps: {
                std.debug.print("[dsv41-prof] warning: failed to init --profile full kernel trace on dev {d}: {s}\n", .{ dev_indices[0], @errorName(err) });
                break :blk_ps null;
            };
        }
        const mega_prof_buf: ?hal.GpuBuf = null;
        const w4a4_prefill = (!is_metal and util.env.getW4A4Prefill());
        const dlc_bypass_mode: hi2_cache_hint.DlcBypassMode = hi2_cache_hint.parseDlcBypassMode(
            if (std.c.getenv("HIX2_KIR_DLC_BYPASS")) |raw| std.mem.sliceTo(raw, 0) else null,
        );
        if (w4a4_prefill) {
            std.debug.print("[hix2-warn] HIX2_W4A4_PREFILL=1 enables EXPERIMENTAL lossy W4A4 prefill (default off; measure KLD/needles before use)\n", .{});
        }
        const fitq2_cpu_tail: ?*Fitq2CpuTailState = if (!is_metal and w_ranks.len >= 1 and w_ranks.len <= abi.HIX2_TP_MAX_WORLD and w_ranks[0].quant_mode == .fitq2 and fitq2_experts.cpuTailEnabled()) blk: {
            const h_dim: usize = mc.hidden_size;
            const i_dim: usize = w_ranks[0].tp_plan.moe_inter_local;
            var uniform_inter = (h_dim % cold_expert_v7.FITQ2_A8_BLOCK_SIZE == 0) and (i_dim % cold_expert_v7.FITQ2_A8_BLOCK_SIZE == 0) and i_dim > 0;
            for (w_ranks) |wr| {
                if (wr.tp_plan.moe_inter_local != i_dim or wr.fitq2_pager == null) {
                    uniform_inter = false;
                    break;
                }
            }
            if (!uniform_inter) {
                std.debug.print("[dsv41-cpu-tail] skipped (non-uniform moe_inter_local or missing pager)\n", .{});
                break :blk null;
            }
            break :blk try Fitq2CpuTailState.init(allocator, device, dev_indices, h_dim, i_dim, @intCast(mc.num_experts_per_tok));
        } else null;
        errdefer if (fitq2_cpu_tail) |st| st.deinit(allocator, device, dev_indices);
        return .{
            .allocator = allocator,
            .io = io,
            .device = device,
            .is_metal = is_metal,
            .rcfg = rcfg,
            .fitq2_greedy_order = greedy_order,
            .fitq2_prefill = fitq2_projection.Prefill.select(util.env.getSlice(util.env.Names.ds41_fitq2_prefill_tile) orelse "", ranks.len, all_gfx1030),
            .fitq2_prefill_tile = fitq2_projection.PrefillTile.select(util.env.getSlice(util.env.Names.ds41_fitq2_prefill_tile) orelse "", ranks.len, all_gfx1030),
            .prof_phases = prof_phases,
            .prof_prefill = prof_prefill,
            .prof_sys_freq = prof_sys_freq,
            .prof_ts_sigs = prof_ts_sigs,
            .prof_ts_buckets = prof_ts_buckets,
            .prof_session = prof_session,
            .mega_prof_buf = mega_prof_buf,
            .mega_profile_va = 0,
            .prof_decode_from = prof_decode_from orelse 0,
            .prof_decode_remaining = if (prof_decode_from != null) 16 else 0,
            .prof_other_rank_sigs = prof_other_rank_sigs,
            .w4a4_prefill = w4a4_prefill,
            .fitq2_wide_groups = util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_WIDE_GROUPS") orelse "0"),
            .fitq2_verify_pipe = backend_kind == .kfd_aql and ranks.len == 4 and
                util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_VERIFY_PIPE") orelse "0"),
            .joint_mla_check = util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_CHECK_JOINT_MLA") orelse "0"),
            .fitq2_rope_batch = backend_kind == .kfd_aql and ranks.len == 4 and
                util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_ROPE_BATCH") orelse "0"),
            .fitq2_joint_mla = backend_kind == .kfd_aql and ranks.len == 4 and
                util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_JOINT_MLA") orelse "0"),
            .fitq2_group_index_supported = ranks.len == 4 and !is_metal and device.gfxTarget(dev_indices[0]) == hal.parseGfxTarget("gfx1030"),
            .fitq2_dense_verify = !is_metal and util.env.parseBoolTrue(util.env.getSlice(util.env.Names.ds41_fitq2_dense_verify) orelse "0"),
            .dlc_bypass_mode = dlc_bypass_mode,
            .m1_kernel_override = m1_ov,
            .i8_idx_mode = util.env.getDsv41I8IdxMode(),
            .kv_i8_mode = util.env.getDsv41KvI8Mode(),
            .mega_mode = util.env.getDsv41MegaMode(),
            .shared_shard_mode = weights_mod.sharedShardModeFromEnv(util.env.getDsv41SharedShardMode()),
            .router_i8_mode = util.env.getDsv41RouterI8Mode(),
            .mhc_tile_mode = util.env.getDsv41MhcTileMode(),
            .ranks = ranks,
            .fitq2_joint_shardq = false,
            .fitq2_cpu_tail = fitq2_cpu_tail,
            .fitq2_decode_tp_group = fitq2_decode_tp_group,
            .tp_group = tp_group,
            .tp_queues = tp_queues,
            .host_rids = host_rids,
            .host_wts = host_wts,
            .eids_host = eids_host,
            .engram_row_ids_host = engram_row_ids_host,
            .engram_row_slot_stride = engram_row_slot_stride,
            .dspark_taps_va = rank_dspark_taps_va[0],
            .rank_dspark_taps_va = rank_dspark_taps_va,
            .verify_logits_cap = verify_cap,
            .scratch_arena = ranks[0].scratch_arena,
        };
    }

    pub fn deinit(self: *Runner) void {
        self.cancelPrefetchEngram();
        if (self.steer) |*st| {
            st.deinit();
            self.steer = null;
        }
        if (self.act_prog) |*ap| {
            ap.deinit();
            self.act_prog = null;
        }
        if (self.resid_capture) |*rc| {
            rc.deinit(self.device);
            self.resid_capture = null;
        }
        if (self.expert_profile_sampler) |*ep| {
            self.flushExpertProfile();
            ep.deinit(self.device);
            self.expert_profile_sampler = null;
        }
        for (&self.engram_async_slots) |*st| st.deinit();
        for (&self.decode_graphs) |*gs| gs.deinit(self.allocator);
        for (&self.verify_graphs) |*gs| gs.deinit(self.allocator);
        for (&self.mega_sessions) |*ms| ms.deinit();
        if (self.eids_host.len > 0) self.allocator.free(self.eids_host);
        if (self.engram_row_ids_host.len > 0) self.allocator.free(self.engram_row_ids_host);
        if (self.prof_session) |ps| {
            ps.printSummaryDebug();
            ps.deinit(true);
            self.prof_session = null;
        }
        if (self.mega_prof_buf) |mb| {
            self.device.freeMem(mb);
            self.mega_prof_buf = null;
            self.mega_profile_va = 0;
        }
        if (self.prof_ts_sigs.len > 0) {
            const dev0 = self.ranks[0].dev_idx;
            for (self.prof_ts_sigs) |s| self.device.freeSignal(dev0, s);
            for (self.prof_other_rank_sigs, 0..) |s, i| self.device.freeSignal(self.ranks[1 + i / self.prof_ts_sigs.len].dev_idx, s);
            if (self.prof_other_rank_sigs.len > 0) self.allocator.free(self.prof_other_rank_sigs);
            self.allocator.free(self.prof_ts_sigs);
            self.allocator.free(self.prof_ts_buckets);
        }
        if (self.fitq2_cpu_tail) |st| {
            st.printSummary();
            var dev_ids: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
            for (self.ranks, 0..) |rk, ri| dev_ids[ri] = rk.dev_idx;
            st.deinit(self.allocator, self.device, dev_ids[0..self.ranks.len]);
            self.fitq2_cpu_tail = null;
        }
        if (self.fitq2_decode_tp_group) |*tp| tp.deinit();
        if (self.tp_group) |*tp| tp.deinit();
        self.allocator.free(self.host_wts);
        self.allocator.free(self.host_rids);
        for (self.ranks) |*rk| {
            rk.fitq2_bytes.deinit(self.allocator);
            if (rk.fitq2_stage_overlap) |stage| stage.deinit(self.allocator, self.device, rk.dev_idx);
            if (rk.host_uniq_eids.len > 0) self.allocator.free(rk.host_uniq_eids);
            if (rk.host_wave_wts.len > 0) self.allocator.free(rk.host_wave_wts);
            if (rk.host_wave_rids.len > 0) self.allocator.free(rk.host_wave_rids);
            if (rk.engram_arena) |*ea| ea.deinit(self.device);
            rk.scratch_arena.deinit(self.device);
            if (rk.owns_sig) self.device.freeSignal(rk.dev_idx, rk.sig);
            if (rk.owns_q) self.device.destroyQueue(rk.q);
        }
        self.allocator.free(self.ranks);
    }

    pub fn baseKernels(self: *const Runner) mtp_mod.BaseDs41Kernels {
        const rk0 = &self.ranks[0];
        return .{
            .embed_gather = rk0.k.embed_gather,
            .rmsnorm = rk0.k.rmsnorm,
            .mhc_gates_p1 = rk0.k.mhc_gates_p1,
            .mhc_gates_p2 = rk0.k.mhc_gates_p2,
            .mhc_pre_mix = rk0.k.mhc_pre_mix,
            .mhc_combine = rk0.k.mhc_combine,
            .mhc_collapse = rk0.k.mhc_collapse,
            .rope_partial = rk0.k.rope_partial,
            .strided_copy_2d = rk0.k.strided_copy_2d,
            .copy_rows = rk0.k.copy_rows,
            .router_p1 = rk0.k.router_p1,
            .router_p2 = rk0.k.router_p2,
            .clamped_swiglu = rk0.k.clamped_swiglu,
            .moe_accum = rk0.k.moe_accum,
            .dense_bf16_gemv = rk0.k.dense_bf16_gemv,
            .argmax_f32 = rk0.k.argmax_f32,
            .argmax_pair_f32 = rk0.k.argmax_pair_f32,
            .ep_filter_routes = rk0.k.ds41_ep_filter_routes,
        };
    }

    const AsyncEngramState = struct {
        io: std.Io = std.Io.Threaded.global_single_threaded.io(),
        mu: std.Io.Mutex = .init,
        cv: std.Io.Condition = .init,
        has_job: bool = false,
        job_done: bool = true,
        stop_req: bool = false,
        worker: ?std.Thread = null,

        er: *engram_mod.EngramRuntimeData = undefined,
        // Two prompts have independent output banks but share a mutable
        // cache and IO pool per table. Consume a table only after its
        // predecessor has published the corresponding bank on all ranks.
        predecessor: ?*const AsyncEngramState = null,
        report_expansion: bool = false,
        cache_expansion: bool = false,
        parallel_expansion: bool = false,
        wide_expansion: bool = false,
        dual_expansion: bool = false,
        position: u32 = 0,
        ea_host: [*]u8 = undefined,
        raw_q_s: [engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 }),
        raw_sc_s: [engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 }),
        n_ranks: usize = 1,
        rank_ea_hosts: [abi.HIX2_TP_MAX_WORLD]?[*]u8 = @splat(null),
        rank_raw_q_s: [abi.HIX2_TP_MAX_WORLD][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 })),
        rank_raw_sc_s: [abi.HIX2_TP_MAX_WORLD][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 })),
        row_ids_base: [*]u64 = undefined,
        slot_stride: usize = 0,
        m_tokens: usize = 0,
        ready: [engram_mod.MAX_ENGRAM_LAYERS]std.atomic.Value(bool) = @splat(std.atomic.Value(bool).init(false)),
        errors: [engram_mod.MAX_ENGRAM_LAYERS]?anyerror = @splat(null),

        fn workerMain(st: *@This()) void {
            while (true) {
                st.mu.lockUncancelable(st.io);
                while (!st.has_job and !st.stop_req) {
                    st.cv.waitUncancelable(st.io, &st.mu);
                }
                const should_stop = st.stop_req and !st.has_job;
                if (!should_stop) st.has_job = false;
                st.mu.unlock(st.io);
                if (should_stop) return;

                st.run();

                st.mu.lockUncancelable(st.io);
                st.job_done = true;
                st.cv.broadcast(st.io);
                st.mu.unlock(st.io);
            }
        }

        fn run(st: *@This()) void {
            // Each table owns disjoint packed rows, scratch space and rank
            // slices. Join before the next chunk can reuse any of them.
            if (st.dual_expansion and st.er.layout.n_layers == 2) {
                if (std.Thread.spawn(.{}, runSlot, .{ st, 1 })) |peer| {
                    st.runSlot(0);
                    peer.join();
                    std.debug.print("[fitq2-engram-dual] pos={d}\n", .{st.position});
                    return;
                } else |_| {}
            }
            for (0..st.er.layout.n_layers) |es| {
                st.runSlot(es);
                if (st.errors[es]) |e| {
                    for (es + 1..st.er.layout.n_layers) |remaining| st.failSlot(remaining, e);
                    return;
                }
            }
        }

        fn runSlot(st: *@This(), es: usize) void {
            if (st.predecessor) |prev| {
                prev.waitSlot(es) catch |err| {
                    st.failSlot(es, err);
                    return;
                };
            }
            const tbl = st.er.nvme.tables[es] orelse {
                st.failSlot(es, error.MissingEngramWeights);
                return;
            };
            const n_cols = st.er.layout.layers[es].n_hash_cols;
            const row_ids = st.row_ids_base[es * st.slot_stride .. es * st.slot_stride + st.m_tokens * n_cols];
            const q_buf = st.ea_host + st.raw_q_s[es].offset;
            const sc_buf = st.ea_host + st.raw_sc_s[es].offset;
            const q_bytes = st.m_tokens * n_cols * tbl.projectionRowBytes();
            const sc_bytes = st.m_tokens * n_cols * tbl.n_scales;
            var stats: engram_mod.EngramNvmeStore.ProjectionStats = .{ .io = st.io, .parallel = st.parallel_expansion, .requested_workers = if (st.wide_expansion) (if (st.dual_expansion) 24 else 48) else 0, .cache = st.cache_expansion, .reset = st.position == 0 };
            st.er.nvme.project(es, row_ids, q_buf[0..q_bytes], sc_buf[0..sc_bytes], if (st.report_expansion) &stats else null) catch |e| {
                st.failSlot(es, e);
                return;
            };
            for (1..st.n_ranks) |ri| {
                if (st.rank_ea_hosts[ri]) |dst_host| {
                    @memcpy((dst_host + st.rank_raw_q_s[ri][es].offset)[0..q_bytes], q_buf[0..q_bytes]);
                    @memcpy((dst_host + st.rank_raw_sc_s[ri][es].offset)[0..sc_bytes], sc_buf[0..sc_bytes]);
                }
            }
            st.ready[es].store(true, .release);
            if (stats.parallel_rows != 0) std.debug.print("[fitq2-engram-pool] pos={d} table={d} rows={d} workers={d}\n", .{ st.position, es, stats.parallel_rows, stats.workers });
            if (st.report_expansion) std.debug.print("[fitq2-engram-cpu] pos={d} table={d} cache={} rows={d} hits={d} gather_us={d} expand_us={d}\n", .{ st.position, es, stats.cache, row_ids.len, stats.hits, stats.gather_us, stats.expand_us });
        }

        fn failSlot(st: *@This(), es: usize, err: anyerror) void {
            st.errors[es] = err;
            st.ready[es].store(true, .release);
        }

        fn waitSlot(st: *const @This(), es: usize) !void {
            const measure = st.report_expansion and !st.ready[es].load(.acquire);
            const before = if (measure) std.Io.Timestamp.now(st.io, .awake) else undefined;
            while (!st.ready[es].load(.acquire)) std.Thread.yield() catch {};
            if (measure) std.debug.print("[fitq2-engram-blocked] pos={d} table={d} us={d}\n", .{ st.position, es, @divTrunc(before.durationTo(std.Io.Timestamp.now(st.io, .awake)).nanoseconds, 1000) });
            if (st.errors[es]) |e| return e;
        }

        fn waitIdle(st: *@This()) void {
            if (st.worker == null) return;
            st.mu.lockUncancelable(st.io);
            while (!st.job_done) st.cv.waitUncancelable(st.io, &st.mu);
            st.mu.unlock(st.io);
        }

        fn join(st: *@This()) void {
            st.waitIdle();
        }

        fn deinit(st: *@This()) void {
            if (st.worker) |th| {
                st.mu.lockUncancelable(st.io);
                st.stop_req = true;
                st.cv.broadcast(st.io);
                st.mu.unlock(st.io);
                th.join();
                st.worker = null;
            }
        }
    };

    pub fn cancelPrefetchEngram(self: *Runner) void {
        if (self.prefetch_eng.active) {
            self.engram_async_slots[self.prefetch_eng.buf_idx].join();
            self.prefetch_eng.active = false;
        }
    }

    fn computeEngramRowIds(
        self: *Runner,
        er: *const engram_mod.EngramRuntimeData,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        batch_slots_opt: ?[]const BatchSlotRef,
        row_base_off: usize,
        slot_stride: usize,
    ) !void {
        const m_tokens = tokens.len;
        if (batch_slots_opt) |bs| {
            if (bs.len != m_tokens) return error.LengthMismatch;
            for (bs, 0..) |bs_ref, bi| {
                var tmp_ng: engram_mod.NgramHashState = undefined;
                var ng: *engram_mod.NgramHashState = undefined;
                var own_ng = false;
                if (bs_ref.ngram) |ext_ng| {
                    ng = ext_ng;
                } else {
                    tmp_ng = engram_mod.NgramHashState.init(self.allocator);
                    own_ng = true;
                    ng = &tmp_ng;
                }
                defer if (own_ng) tmp_ng.deinit();
                const hash_start: u32 = if (own_ng) 0 else bs_ref.start_pos;
                for (0..er.layout.n_layers) |es| {
                    const n_cols = er.layout.layers[es].n_hash_cols;
                    const row_ids = self.engram_row_ids_host[row_base_off + es * slot_stride + bi * n_cols ..][0..n_cols];
                    try ng.computeLayerHashes(&er.layout, &er.tmap, tokens[bi .. bi + 1], hash_start, null, es, row_ids);
                }
            }
            return;
        }
        var tmp_ng: engram_mod.NgramHashState = undefined;
        var ng: *engram_mod.NgramHashState = undefined;
        var own_ng = false;
        if (ngram_opt) |ext_ng| {
            ng = ext_ng;
        } else {
            tmp_ng = engram_mod.NgramHashState.init(self.allocator);
            own_ng = true;
            ng = &tmp_ng;
        }
        defer if (own_ng) tmp_ng.deinit();

        const hash_start: u32 = if (own_ng) 0 else start_pos;
        for (0..er.layout.n_layers) |es| {
            const n_cols = er.layout.layers[es].n_hash_cols;
            const row_ids = self.engram_row_ids_host[row_base_off + es * slot_stride ..][0 .. m_tokens * n_cols];
            try ng.computeLayerHashes(&er.layout, &er.tmap, tokens, hash_start, null, es, row_ids);
        }
    }

    fn startEngramAsync(
        self: *Runner,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        batch_slots_opt: ?[]const BatchSlotRef,
        buf_idx: u1,
        out_state: *AsyncEngramState,
    ) !bool {
        if (self.rcfg.allow_no_engram) return false;
        const rk0 = &self.ranks[0];
        const er = if (rk0.w.engram) |*e| e else return false;
        out_state.waitIdle();

        const m_tokens = tokens.len;
        const ea = rk0.engram_arena orelse return error.MissingHostPtr;
        const ea_host = ea.buf.host_ptr orelse return error.MissingHostPtr;
        const slot_stride = self.engram_row_slot_stride;
        const row_base_off = @as(usize, buf_idx) * er.layout.n_layers * slot_stride;
        try self.computeEngramRowIds(er, tokens, start_pos, ngram_opt, batch_slots_opt, row_base_off, slot_stride);
        var rank_ea_hosts: [abi.HIX2_TP_MAX_WORLD]?[*]u8 = @splat(null);
        var rank_raw_q_s: [abi.HIX2_TP_MAX_WORLD][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 }));
        var rank_raw_sc_s: [abi.HIX2_TP_MAX_WORLD][engram_mod.MAX_ENGRAM_LAYERS]VramSlice = @splat(@splat(.{ .va = 0, .offset = 0, .size = 0 }));
        for (self.ranks[1..], 1..) |*rk, ri| {
            const ea_r = rk.engram_arena orelse return error.MissingHostPtr;
            rank_ea_hosts[ri] = ea_r.buf.host_ptr orelse return error.MissingHostPtr;
            rank_raw_q_s[ri] = rk.engram_raw_q_s[buf_idx];
            rank_raw_sc_s[ri] = rk.engram_raw_sc_s[buf_idx];
        }
        if (out_state.worker == null) {
            out_state.stop_req = false;
            out_state.has_job = false;
            out_state.job_done = true;
            out_state.worker = try std.Thread.spawn(.{}, AsyncEngramState.workerMain, .{out_state});
        }
        out_state.er = er;
        out_state.position = start_pos;
        out_state.report_expansion = self.ranks.len == 4 and m_tokens >= 256 and rk0.w.quant_mode == .fitq2 and
            util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_PF_BYTES") orelse "0");
        out_state.cache_expansion = self.pf_options.expanded;
        out_state.parallel_expansion = self.pf_options.parallel;
        out_state.wide_expansion = self.pf_options.wide and self.pf_options.parallel and out_state.report_expansion;
        out_state.dual_expansion = self.pf_options.dual and self.pf_options.parallel and out_state.report_expansion;
        out_state.ea_host = ea_host;
        out_state.raw_q_s = rk0.engram_raw_q_s[buf_idx];
        out_state.raw_sc_s = rk0.engram_raw_sc_s[buf_idx];
        out_state.n_ranks = self.ranks.len;
        out_state.rank_ea_hosts = rank_ea_hosts;
        out_state.rank_raw_q_s = rank_raw_q_s;
        out_state.rank_raw_sc_s = rank_raw_sc_s;
        out_state.row_ids_base = self.engram_row_ids_host[row_base_off..].ptr;
        out_state.slot_stride = slot_stride;
        out_state.m_tokens = m_tokens;
        out_state.errors = @splat(null);
        for (&out_state.ready) |*r| r.store(false, .monotonic);

        out_state.mu.lockUncancelable(out_state.io);
        out_state.job_done = false;
        out_state.has_job = true;
        out_state.cv.signal(out_state.io);
        out_state.mu.unlock(out_state.io);
        return true;
    }

    fn startPrefetchEngram(
        self: *Runner,
        kv: *const KvState,
        hint: EngramPrefetchHint,
        buf_idx: u1,
    ) !void {
        const rk0 = &self.ranks[0];
        if (hint.tokens.len == 0 or hint.tokens.len > self.rcfg.max_chunk) return;
        if (rk0.w.has_offloaded_moe or self.prof_phases or self.rcfg.allow_no_engram or rk0.w.engram == null) return;
        self.cancelPrefetchEngram();
        if (try self.startEngramAsync(hint.tokens, hint.start_pos, hint.ngram_opt, null, buf_idx, &self.engram_async_slots[buf_idx])) {
            self.prefetch_eng = .{
                .active = true,
                .kv_window_va = hint.slot_window orelse kv.window_va,
                .scheduled = hint.slot_window != null,
                .start_pos = hint.start_pos,
                .m_tokens = hint.tokens.len,
                .first_tok = hint.tokens[0],
                .last_tok = hint.tokens[hint.tokens.len - 1],
                .buf_idx = buf_idx,
            };
        }
    }

    fn prepareEngram(
        self: *Runner,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        batch_slots_opt: ?[]const BatchSlotRef,
    ) !void {
        if (self.rcfg.allow_no_engram) return;
        const rk0 = &self.ranks[0];
        const er = if (rk0.w.engram) |*e| e else return;

        const m_tokens = tokens.len;
        const slot_stride = self.engram_row_slot_stride;
        try self.computeEngramRowIds(er, tokens, start_pos, ngram_opt, batch_slots_opt, 0, slot_stride);
        const ea0 = rk0.engram_arena orelse return error.MissingHostPtr;
        const ea0_host = ea0.buf.host_ptr orelse return error.MissingHostPtr;
        // All Engram layers' rows in one round (one storage round trip, not one per layer).
        var reqs: [engram_mod.MAX_ENGRAM_LAYERS]engram_mod.EngramNvmeStore.GatherReq = undefined;
        const n_eng = @min(er.layout.n_layers, engram_mod.MAX_ENGRAM_LAYERS);
        for (0..n_eng) |es| {
            const tbl = er.nvme.tables[es] orelse return error.MissingEngramWeights;
            const n_cols = er.layout.layers[es].n_hash_cols;
            const q_buf = ea0_host + rk0.engram_raw_q_s[0][es].offset;
            const sc_buf = ea0_host + rk0.engram_raw_sc_s[0][es].offset;
            reqs[es] = .{
                .slot = es,
                .row_ids = self.engram_row_ids_host[es * slot_stride ..][0 .. m_tokens * n_cols],
                .out_q = q_buf[0 .. m_tokens * n_cols * tbl.projectionRowBytes()],
                .out_sc = sc_buf[0 .. m_tokens * n_cols * tbl.n_scales],
                .stage_projection = true,
            };
        }
        try er.nvme.gatherRowsMulti(reqs[0..n_eng]);
        for (0..n_eng) |es| {
            const q_buf = reqs[es].out_q.ptr;
            const sc_buf = reqs[es].out_sc.ptr;
            const q_bytes = reqs[es].out_q.len;
            const sc_bytes = reqs[es].out_sc.len;
            for (self.ranks[1..]) |*rk| {
                const ea = rk.engram_arena orelse return error.MissingHostPtr;
                const ea_host = ea.buf.host_ptr orelse return error.MissingHostPtr;
                @memcpy((ea_host + rk.engram_raw_q_s[0][es].offset)[0..q_bytes], q_buf[0..q_bytes]);
                @memcpy((ea_host + rk.engram_raw_sc_s[0][es].offset)[0..sc_bytes], sc_buf[0..sc_bytes]);
            }
        }
    }

    fn prepareEngramSlot(
        self: *Runner,
        slot: usize,
        buf_idx: u3,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
    ) !void {
        if (self.rcfg.allow_no_engram) return;
        const rk0 = &self.ranks[0];
        const er = if (rk0.w.engram) |*e| e else return;
        if (slot >= er.layout.n_layers or slot >= engram_mod.MAX_ENGRAM_LAYERS) return error.InvalidArgs;

        const m_tokens = tokens.len;
        const slot_stride = self.engram_row_slot_stride;
        try self.computeEngramRowIds(er, tokens, start_pos, ngram_opt, null, 0, slot_stride);
        const ea0 = rk0.engram_arena orelse return error.MissingHostPtr;
        const ea0_host = ea0.buf.host_ptr orelse return error.MissingHostPtr;
        const tbl = er.nvme.tables[slot] orelse return error.MissingEngramWeights;
        const n_cols = er.layout.layers[slot].n_hash_cols;
        const q_buf = ea0_host + rk0.engram_raw_q_s[buf_idx][slot].offset;
        const sc_buf = ea0_host + rk0.engram_raw_sc_s[buf_idx][slot].offset;
        const reqs = [_]engram_mod.EngramNvmeStore.GatherReq{.{
            .slot = slot,
            .row_ids = self.engram_row_ids_host[slot * slot_stride ..][0 .. m_tokens * n_cols],
            .out_q = q_buf[0 .. m_tokens * n_cols * tbl.projectionRowBytes()],
            .out_sc = sc_buf[0 .. m_tokens * n_cols * tbl.n_scales],
            .stage_projection = true,
        }};
        try er.nvme.gatherRowsMulti(&reqs);
        const q_bytes = reqs[0].out_q.len;
        const sc_bytes = reqs[0].out_sc.len;
        for (self.ranks[1..]) |*rk| {
            const ea = rk.engram_arena orelse return error.MissingHostPtr;
            const ea_host = ea.buf.host_ptr orelse return error.MissingHostPtr;
            @memcpy((ea_host + rk.engram_raw_q_s[buf_idx][slot].offset)[0..q_bytes], q_buf[0..q_bytes]);
            @memcpy((ea_host + rk.engram_raw_sc_s[buf_idx][slot].offset)[0..sc_bytes], sc_buf[0..sc_bytes]);
        }
    }

    fn copyWindowRange(
        self: *const Runner,
        rk: *const RankState,
        src_va: u64,
        src_stride: u32,
        dst_va: u64,
        dst_stride: u32,
        n_layers: u32,
        n_elems: u32,
    ) !void {
        const tot = n_layers * n_elems;
        if (tot == 0) return;
        try self.sub(rk, rk.k.strided_copy_2d, .{ (tot + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
            .src_va = src_va,
            .dst_va = dst_va,
            .m_tokens = n_layers,
            .width = n_elems,
            .src_stride = src_stride,
            .dst_stride = dst_stride,
        });
    }

    fn saveVerifyBackup(self: *const Runner, kv: *const KvState, start_pos: u32, m_tokens: u32) !void {
        const hd = kv.kv_stride_elems;
        const win_cap = kv.window_cap;
        const s0 = start_pos % win_cap;
        const part1 = @min(m_tokens, win_cap - s0);
        const part2 = m_tokens - part1;
        const win_stride = win_cap * hd;
        const bk_stride = kv.max_verify_tokens * hd;
        for (self.ranks, 0..) |*rk, ri| {
            const rkv = &kv.ranks[ri];
            try self.copyWindowRange(
                rk,
                rkv.window_va + @as(u64, s0) * hd * 2,
                win_stride,
                rkv.window_backup_va,
                bk_stride,
                kv.n_layers,
                part1 * hd,
            );
            if (part2 > 0) {
                try self.copyWindowRange(
                    rk,
                    rkv.window_va,
                    win_stride,
                    rkv.window_backup_va + @as(u64, part1) * hd * 2,
                    bk_stride,
                    kv.n_layers,
                    part2 * hd,
                );
            }
        }
    }

    /// Restores rejected KV window slots and uneven ratio-2 partial buffers after MTP verify mismatch.
    pub fn restoreVerifyBackup(
        self: *const Runner,
        kv: *const KvState,
        start_pos: u32,
        n_acc: u32,
        n_drafted: u32,
    ) !void {
        const hd = kv.kv_stride_elems;
        const win_cap = kv.window_cap;
        const valid_end = start_pos + n_acc + 1;
        const n_rej = n_drafted - n_acc;
        const win_stride = win_cap * hd;
        const bk_stride = kv.max_verify_tokens * hd;

        for (self.ranks, 0..) |*rk, ri| {
            const rkv = &kv.ranks[ri];
            if (n_rej > 0) {
                const s_rej = valid_end % win_cap;
                const part1 = @min(n_rej, win_cap - s_rej);
                const part2 = n_rej - part1;
                const bk_off = @as(u64, n_acc + 1) * hd * 2;
                try self.copyWindowRange(
                    rk,
                    rkv.window_backup_va + bk_off,
                    bk_stride,
                    rkv.window_va + @as(u64, s_rej) * hd * 2,
                    win_stride,
                    kv.n_layers,
                    part1 * hd,
                );
                if (part2 > 0) {
                    try self.copyWindowRange(
                        rk,
                        rkv.window_backup_va + bk_off + @as(u64, part1) * hd * 2,
                        bk_stride,
                        rkv.window_va,
                        win_stride,
                        kv.n_layers,
                        part2 * hd,
                    );
                }
            }

            if ((valid_end & 1) == 1) {
                for (0..kv.n_owners) |oi| {
                    if (rkv.owner_ratios[oi] <= 1) continue;
                    const saved = kv.verifyCompRow(ri, oi, n_acc);
                    try self.sub(rk, rk.k.copy_rows, .{ (hd + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                        .src_va = saved.kv,
                        .dst_va = rkv.partial_kv_vas[oi],
                        .n_elems = hd,
                        .pad0 = 0,
                    });
                    try self.sub(rk, rk.k.copy_rows, .{ (hd + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                        .src_va = saved.gate,
                        .dst_va = rkv.partial_gate_vas[oi],
                        .n_elems = hd,
                        .pad0 = 0,
                    });
                }
            }
        }

        for (self.ranks) |*rk| {
            try self.device.submitBarrier(rk.q, &.{}, rk.sig_ptr);
            self.device.flushQueue(rk.q);
        }
        for (self.ranks) |*rk| {
            try self.device.waitSignal(rk.q, rk.sig_ptr, 60_000_000_000);
        }
    }

    const GateNormArgs = extern struct {
        gates: abi.Hix2Ds41MhcGatesSplitArgs,
        norm: abi.Hix2Ds41RmsNormArgs,
        comptime {
            if (@sizeOf(@This()) != 136 or @offsetOf(@This(), "norm") != 80) @compileError("invalid gate_norm layout");
        }
    };

    fn readGateNorm(self: *Runner, rk: *const RankState, args: GateNormArgs, dst: []u8) !void {
        try self.syncAll();
        const buf = rk.scratch_arena.buf;
        const cut = @as(usize, args.gates.m_tokens) * 24 * 4;
        const g = args.gates.out_gates_va;
        const n = args.norm.out_va;
        if (g < buf.va or n < buf.va or g - buf.va + cut > buf.size or n - buf.va + dst.len - cut > buf.size) return error.InvalidArgs;
        try self.device.copyD2H(dst[0..cut], buf, @intCast(g - buf.va));
        try self.device.copyD2H(dst[cut..], buf, @intCast(n - buf.va));
    }

    fn submitGateNorm(self: *Runner, rk: *const RankState, args: GateNormArgs, check: bool) !void {
        const m = args.gates.m_tokens;
        const size = @as(usize, m) * (24 * 4 + args.norm.hidden * 2);
        const scratch = if (check) try self.allocator.alloc(u8, 2 * size) else null;
        defer if (scratch) |mem| self.allocator.free(mem);
        if (scratch) |mem| {
            try self.sub(rk, rk.k.mhc_gates_p2, .{ m, 1, 1 }, .{ 32, 1, 1 }, args.gates);
            try self.sub(rk, rk.k.rmsnorm, .{ m, 1, 1 }, .{ 256, 1, 1 }, args.norm);
            try self.readGateNorm(rk, args, mem[0..size]);
        }
        try self.sub(rk, rk.k.gate_norm.?, .{ m, 2, 1 }, .{ 256, 1, 1 }, args);
        if (scratch) |mem| {
            try self.readGateNorm(rk, args, mem[size..]);
            if (!std.mem.eql(u8, mem[0..size], mem[size..])) return error.GateNormMismatch;
            std.debug.print("[gate-norm-exact] rows={d} rank={d} bytes={d}\n", .{ m, rk.dev_idx, size });
        }
    }

    fn sub(self: *const Runner, rk: *const RankState, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernelEx(rk.q, kd, grid, block, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false });
    }

    fn engramSdot4StagingScOff(
        m_tokens: u32,
        n_cols: u32,
        embed_head_dim: u32,
        wkv_k_cols: u32,
        raw_q_size: usize,
        raw_sc_size: usize,
        emb_size: usize,
    ) ?usize {
        if (m_tokens <= 8 or (embed_head_dim & 31) != 0) return null;
        if (@as(usize, n_cols) * embed_head_dim != wkv_k_cols) return null;
        const q_bytes: usize = @as(usize, m_tokens) * n_cols * embed_head_dim;
        const sc_bytes: usize = @as(usize, m_tokens) * n_cols * (embed_head_dim >> 5);
        if (q_bytes == 0 or sc_bytes == 0 or (q_bytes & 3) != 0 or (sc_bytes & 3) != 0) return null;
        if (q_bytes > raw_q_size or sc_bytes > raw_sc_size) return null;
        const sc_off = std.mem.alignForward(usize, q_bytes, 256);
        if (sc_off + sc_bytes > emb_size) return null;
        return sc_off;
    }

    fn launchEngramWkv(
        self: *const Runner,
        rk: *const RankState,
        el: weights_mod.EngramLayerWeights,
        m_tokens: u32,
        engram_buf_idx: u3,
    ) !void {
        const er = &rk.w.engram.?;
        const n_cols: u32 = @intCast(er.layout.layers[el.slot].n_hash_cols);
        const raw_q_sl = rk.engram_raw_q_s[engram_buf_idx][el.slot];
        const raw_sc_sl = rk.engram_raw_sc_s[engram_buf_idx][el.slot];
        const dst_kv_va = if (el.wkv_sharded) rk.engram_kv_shard_va else rk.engram_kv_va;
        const wkv = switch (el.wkv) {
            .fitq2 => |matrix| {
                const fitq = if (rk.engram_fitq2) |*state| state else return error.MissingFitq2Kernels;
                const input_cols = n_cols * el.embed_head_dim;
                if (matrix.desc.k_cols != input_cols) return error.InvalidFitq2ProjectionShape;
                // Engram WKV bypasses configureFitq2Proj. Apply the configured
                // prefill tile (e.g. 64x128 on TP4 gfx1030) and preserve the
                // one-token reduction during verification on a local copy.
                var projection = matrix;
                projection.prefill = self.fitq2_prefill;
                projection.prefill_tile = self.fitq2_prefill_tile;
                projection.greedy_order = self.fitq2_ordered_verify;
                return projection.submit(self.device, rk.q, &fitq.kernels, fitq.scratch, raw_q_sl.va, input_cols, dst_kv_va, matrix.desc.r_total, m_tokens, .{ .flush_doorbell = false });
            },
            .mxfp => |matrix| matrix,
        };
        // Stage raw E4M3 + UE8M0 once from host_pinned into VRAM (reusing engram_emb_va) before sdot4
        // so the 64x128 GEMM never re-reads host_pinned over PCIe N_tiles times.
        if (!self.is_metal and !wkv.is_mxfp4 and wkv.group_size == 32 and (wkv.k_cols & 31) == 0) {
            if (rk.engram_copy_k) |copy_k| {
                if (engramSdot4StagingScOff(m_tokens, n_cols, el.embed_head_dim, wkv.k_cols, raw_q_sl.size, raw_sc_sl.size, rk.engram_emb_size)) |sc_off| {
                    if (rk.mk_opt) |*mk| {
                        if (mk.mxfp8_w8a8_sdot4_64x128 != null) {
                            const q_u32: u32 = @intCast((@as(usize, m_tokens) * n_cols * el.embed_head_dim) >> 2);
                            const sc_u32: u32 = @intCast((@as(usize, m_tokens) * n_cols * (el.embed_head_dim >> 5)) >> 2);
                            const q_grid: u32 = @min((q_u32 + 1023) / 1024, 1024);
                            const sc_grid: u32 = @min((sc_u32 + 1023) / 1024, 1024);
                            try self.sub(rk, copy_k, .{ q_grid, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2CopyBytesU32Args{
                                .src_va = raw_q_sl.va,
                                .dst_va = rk.engram_emb_va,
                                .count_u32 = q_u32,
                                .pad = 0,
                            });
                            try self.sub(rk, copy_k, .{ sc_grid, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2CopyBytesU32Args{
                                .src_va = raw_sc_sl.va,
                                .dst_va = rk.engram_emb_va + sc_off,
                                .count_u32 = sc_u32,
                                .pad = 0,
                            });
                            if (try mtp_mod.launchMxfp8W8a8Sdot4Matmul(
                                self.device,
                                rk.q,
                                mk,
                                wkv,
                                rk.engram_emb_va,
                                rk.engram_emb_va + sc_off,
                                m_tokens,
                                el.embed_head_dim,
                                dst_kv_va,
                            )) return;
                        }
                    }
                }
            }
        }
        try self.sub(rk, rk.engram_dequant_k.?, .{ m_tokens * n_cols, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EngramDequantArgs{
            .raw_q_va = raw_q_sl.va,
            .raw_sc_va = raw_sc_sl.va,
            .out_f16_va = rk.engram_emb_va,
            .token_mask_va = 0,
            .m_tokens = m_tokens,
            .n_hash_cols = n_cols,
            .head_dim = el.embed_head_dim,
            .pad0 = 0,
        });
        try mtp_mod.launchMxfp8Matmul(self.device, rk.q, &rk.mk_opt.?, wkv, rk.engram_emb_va, m_tokens, dst_kv_va);
    }

    fn launchEngramSdot4IslandAllRanks(
        self: *Runner,
        li: usize,
        m_tokens: u32,
        engram_buf_idx: u3,
    ) !bool {
        if (self.is_metal) return false;
        const tp = if (self.tp_group) |*t| t else return false;
        const w = self.ranks.len;
        if (w < 2 or w > abi.HIX2_TP_MAX_WORLD) return false;
        const el0 = self.ranks[0].w.layers[li].engram orelse return false;
        if (el0.wkv != .mxfp) return false;
        const wkv0 = el0.wkv.mxfp;
        if (wkv0.is_mxfp4 or wkv0.group_size != 32 or (wkv0.k_cols & 31) != 0) return false;
        const er0 = self.ranks[0].w.engram orelse return false;
        const n_cols: u32 = @intCast(er0.layout.layers[el0.slot].n_hash_cols);
        const q_bytes: usize = @as(usize, m_tokens) * n_cols * el0.embed_head_dim;
        const sc_bytes: usize = @as(usize, m_tokens) * n_cols * (el0.embed_head_dim >> 5);
        const q_u32: usize = q_bytes >> 2;
        const sc_u32: usize = sc_bytes >> 2;
        if (!tp_group_mod.TpGroup.shouldUseIslandHostGather(
            tp.host_mailbox,
            tp.ag_island_u32[0] != null,
            tp.hier_mode,
            tp.world,
            tp.hier_group_size,
            q_u32,
            tp.max_bytes,
        )) return false;

        const gather_sc = tp_group_mod.TpGroup.shouldUseIslandHostGather(
            tp.host_mailbox,
            tp.ag_island_u32[0] != null,
            tp.hier_mode,
            tp.world,
            tp.hier_group_size,
            sc_u32,
            tp.max_bytes,
        );

        var src_q_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var dst_q_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var src_sc_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var dst_sc_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var sc_offs: [abi.HIX2_TP_MAX_WORLD]usize = undefined;
        for (self.ranks, 0..) |*rk, ri| {
            const el = rk.w.layers[li].engram orelse return false;
            if (el.wkv != .mxfp) return false;
            const wkv = el.wkv.mxfp;
            if (wkv.is_mxfp4 or wkv.group_size != 32 or wkv.k_cols != wkv0.k_cols or el.embed_head_dim != el0.embed_head_dim or el.slot != el0.slot) return false;
            const mk = if (rk.mk_opt) |*m| m else return false;
            if (mk.mxfp8_w8a8_sdot4_64x128 == null) return false;
            const raw_q_sl = rk.engram_raw_q_s[engram_buf_idx][el.slot];
            const raw_sc_sl = rk.engram_raw_sc_s[engram_buf_idx][el.slot];
            const sc_off = engramSdot4StagingScOff(m_tokens, n_cols, el.embed_head_dim, wkv.k_cols, raw_q_sl.size, raw_sc_sl.size, rk.engram_emb_size) orelse return false;
            if (!gather_sc and rk.engram_copy_k == null) return false;
            if (((raw_q_sl.va | rk.engram_emb_va | raw_sc_sl.va | (rk.engram_emb_va + sc_off)) & 15) != 0) return false;
            if (raw_q_sl.va == rk.engram_emb_va or raw_sc_sl.va == rk.engram_emb_va + sc_off) return false;
            src_q_vas[ri] = raw_q_sl.va;
            dst_q_vas[ri] = rk.engram_emb_va;
            src_sc_vas[ri] = raw_sc_sl.va;
            dst_sc_vas[ri] = rk.engram_emb_va + sc_off;
            sc_offs[ri] = sc_off;
        }

        try tp.islandHostGatherU32Async(src_q_vas[0..w], dst_q_vas[0..w], q_u32, self.tp_queues[0..w]);
        if (gather_sc) {
            try tp.islandHostGatherU32Async(src_sc_vas[0..w], dst_sc_vas[0..w], sc_u32, self.tp_queues[0..w]);
        } else {
            const sc_grid: u32 = @min((@as(u32, @intCast(sc_u32)) + 1023) / 1024, 1024);
            for (self.ranks, 0..) |*rk, ri| {
                try self.sub(rk, rk.engram_copy_k.?, .{ sc_grid, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2CopyBytesU32Args{
                    .src_va = src_sc_vas[ri],
                    .dst_va = dst_sc_vas[ri],
                    .count_u32 = @intCast(sc_u32),
                    .pad = 0,
                });
            }
        }

        for (self.ranks, 0..) |*rk, ri| {
            const el = rk.w.layers[li].engram.?;
            const dst_kv_va = if (el.wkv_sharded) rk.engram_kv_shard_va else rk.engram_kv_va;
            const ok = try mtp_mod.launchMxfp8W8a8Sdot4Matmul(
                self.device,
                rk.q,
                &rk.mk_opt.?,
                el.wkv.mxfp,
                rk.engram_emb_va,
                rk.engram_emb_va + sc_offs[ri],
                m_tokens,
                el.embed_head_dim,
                dst_kv_va,
            );
            if (!ok) return error.MissingKernel;
        }
        return true;
    }

    pub fn selectMhcGatesP1Chunks(live_cus: u32, m_tokens: u32, hidden: u32) u32 {
        const cus = @max(@as(u32, 1), live_cus);
        const m_tiles = (m_tokens + 31) / 32;
        const max_chunks = @max(@as(u32, 1), @min(@as(u32, 64), hidden));
        const target_ctas = cus * 8;
        var chunks: u32 = 8;
        while (chunks < max_chunks and m_tiles * chunks < target_ctas) : (chunks *= 2) {}
        return @min(chunks, max_chunks);
    }

    fn submitMhcGatesP1AndP2(
        self: *const Runner,
        rk: *const RankState,
        m_tokens: u32,
        args: abi.Hix2Ds41MhcGatesSplitArgs,
    ) !void {
        if (!self.is_metal and self.mhc_tile_mode != .off) {
            if (m_tokens > 8) {
                if (rk.k.mhc_gates_p1_gemm) |kg| {
                    var g_args = args;
                    const n_chunks = selectMhcGatesP1Chunks(rk.live_cus, m_tokens, args.hidden);
                    g_args.n_chunks = n_chunks;
                    // Keep res_va L3-cached (pad0=0) so rmsnorm_fwht_i8 right after stays hot.
                    g_args.pad0 = 0;
                    try self.sub(rk, kg, .{ 1, n_chunks, (m_tokens + 31) / 32 }, .{ 256, 1, 1 }, g_args);
                    try self.sub(rk, rk.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, g_args);
                    return;
                }
            }
            if (m_tokens >= 5) {
                if (rk.k.mhc_gates_p1_m8) |k8| {
                    try self.sub(rk, k8, .{ 3, args.n_chunks, (m_tokens + 7) / 8 }, .{ 128, 1, 1 }, args);
                    try self.sub(rk, rk.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, args);
                    return;
                }
            }
            if (m_tokens >= 4) {
                if (rk.k.mhc_gates_p1_m4) |k4| {
                    try self.sub(rk, k4, .{ 3, args.n_chunks, (m_tokens + 3) / 4 }, .{ 128, 1, 1 }, args);
                    try self.sub(rk, rk.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, args);
                    return;
                }
            }
            if (m_tokens >= 4) {
                if (rk.k.mhc_gates_p1_gemm) |kg| {
                    var g_args = args;
                    const n_chunks = selectMhcGatesP1Chunks(rk.live_cus, m_tokens, args.hidden);
                    g_args.n_chunks = n_chunks;
                    g_args.pad0 = 0;
                    try self.sub(rk, kg, .{ 1, n_chunks, (m_tokens + 31) / 32 }, .{ 256, 1, 1 }, g_args);
                    try self.sub(rk, rk.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, g_args);
                    return;
                }
            }
        }
        try self.sub(rk, rk.k.mhc_gates_p1, .{ m_tokens, args.n_chunks, 1 }, .{ 128, 1, 1 }, args);
        try self.sub(rk, rk.k.mhc_gates_p2, .{ m_tokens, 1, 1 }, .{ 32, 1, 1 }, args);
    }

    fn canUseMhcCombineCollapse(
        self: *const Runner,
        rk: *const RankState,
        gates_va: u64,
        norm_w_va: u64,
        h: u32,
        res_f32: u32,
    ) bool {
        return !self.is_metal and !self.fitq2_ordered_verify and res_f32 != 0 and h == 5120 and
            rk.k.mhc_combine_collapse != null and
            (rk.res_va & 15) == 0 and (rk.delta_va & 7) == 0 and
            (gates_va & 15) == 0 and (norm_w_va & 7) == 0 and (rk.norm_out_va & 7) == 0;
    }

    fn submitMhcCombineCollapseChunked(
        self: *Runner,
        rk: *RankState,
        gates_va: u64,
        norm_w_va: u64,
        w_is_bf16: bool,
        m_tokens: u32,
        hc: u32,
        h: u32,
        eps: f32,
        res_f32: u32,
    ) !void {
        const sub_cap = deriveMhcNormSubChunk(rk.arch_spec_v, m_tokens, hc, h, res_f32 != 0);
        const res_eb: u64 = 4;
        var m0: u32 = 0;
        while (m0 < m_tokens) : (m0 += sub_cap) {
            const sm: u32 = @min(sub_cap, m_tokens - m0);
            try self.sub(rk, rk.k.mhc_combine_collapse.?, .{ sm, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineCollapseArgs{
                .res_va = rk.res_va + @as(u64, m0) * hc * h * res_eb,
                .delta_va = rk.delta_va + @as(u64, m0) * h * 2,
                .gates_va = gates_va + @as(u64, m0) * mhc_gates_cols * 4,
                .norm_w_va = norm_w_va,
                .out_va = rk.norm_out_va + @as(u64, m0) * h * 2,
                .m_tokens = sm,
                .hidden = h,
                .w_is_bf16 = @intFromBool(w_is_bf16),
                .res_is_f32 = res_f32,
                .rms_eps = eps,
                .pad0 = 0,
            });
        }
    }

    fn submitShardedMhcGates(
        self: *Runner,
        li: usize,
        is_ffn: bool,
        do_combine_first: bool,
        fuse_ffn_collapse: bool,
        cur_gates_vas: []const u64,
        out_gates_vas: []const u64,
        m_tokens: u32,
        hc: u32,
        h: u32,
        eps: f32,
        res_f32: u32,
        sinkhorn_iters: u32,
        hc_eps: f32,
    ) !bool {
        const w = self.ranks.len;
        const m_chunk = computeIdxTokenShard(m_tokens, w, 0).m_chunk;
        const res_eb: u64 = if (res_f32 != 0) 4 else 2;
        var in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var did_collapse = do_combine_first and is_ffn and fuse_ffn_collapse;
        if (did_collapse) {
            for (self.ranks, 0..) |*rk, ri| {
                const lay = &rk.w.layers[li];
                if (!self.canUseMhcCombineCollapse(rk, cur_gates_vas[ri], lay.ffn_norm_va, h, res_f32)) {
                    did_collapse = false;
                    break;
                }
            }
        }
        for (self.ranks, 0..) |*rk, ri| {
            if (do_combine_first) {
                if (did_collapse) {
                    const lay = &rk.w.layers[li];
                    try self.submitMhcCombineCollapseChunked(
                        rk,
                        cur_gates_vas[ri],
                        lay.ffn_norm_va,
                        lay.ffn_norm_is_bf16,
                        m_tokens,
                        hc,
                        h,
                        eps,
                        res_f32,
                    );
                } else {
                    const mhc_gy: u32 = if (self.is_metal) (h + 255) / 256 else (h + 511) / 512;
                    try self.sub(rk, rk.k.mhc_combine, .{ m_tokens, mhc_gy, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
                        .res_va = rk.res_va,
                        .delta_va = rk.delta_va,
                        .gates_va = cur_gates_vas[ri],
                        .m_tokens = m_tokens,
                        .hidden = h,
                        .res_is_f32 = res_f32,
                        .pad0 = 0,
                    });
                }
            }
            const s = computeIdxTokenShard(m_tokens, w, ri);
            if (s.m_loc > 0) {
                const lay = &rk.w.layers[li];
                const hc_w = if (is_ffn) lay.hc_ffn else lay.hc_attn;
                try self.submitMhcGatesP1AndP2(rk, s.m_loc, .{
                    .res_va = rk.res_va + @as(u64, s.m_start) * hc * h * res_eb,
                    .fn_va = hc_w.fn_va,
                    .base_va = hc_w.base_va,
                    .scale_va = hc_w.scale_va,
                    .part_va = rk.mhc_part_va,
                    .out_gates_va = rk.mhc_gates_shard_va,
                    .m_tokens = s.m_loc,
                    .hidden = h,
                    .n_chunks = 64,
                    .sinkhorn_iters = sinkhorn_iters,
                    .hc_eps = hc_eps,
                    .rms_eps = eps,
                    .res_is_f32 = res_f32,
                    .pad0 = 0,
                });
            }
            in_vas[ri] = rk.mhc_gates_shard_va;
            out_vas[ri] = out_gates_vas[ri];
        }
        try self.tp_group.?.allGatherU32Async(
            in_vas[0..w],
            out_vas[0..w],
            @as(usize, m_chunk) * mhc_gates_cols,
            self.tp_queues[0..w],
        );
        return did_collapse;
    }

    const M1KernelSel = struct { kd: hal.KernelDesc, blk: [3]u32, row_div: u32 = 16 };

    fn selectM1Kernel(self: *const Runner, rk: *const RankState, allow_fast: bool) M1KernelSel {
        const mk = rk.k.metal.?;
        if (!allow_fast) return .{ .kd = mk.v6_gemv_a8_sk16, .blk = .{ 512, 1, 1 } };
        return switch (self.m1_kernel_override) {
            1 => .{ .kd = mk.v6_gemv_a8_dsv41_sk16, .blk = .{ 512, 1, 1 } },
            2 => .{ .kd = mk.v6_gemv_a8_dsv41_sk16_h4, .blk = .{ 512, 1, 1 } },
            3 => .{ .kd = mk.v6_gemv_a8_dsv41_c32_h4, .blk = .{ 256, 1, 1 } },
            4 => if (mk.v6_gemv_a8_dsv41_soa_mlp) |m| .{ .kd = m, .blk = .{ 256, 1, 1 } } else .{ .kd = mk.v6_gemv_a8_dsv41_sk16_h4, .blk = .{ 512, 1, 1 } },
            else => if (mk.v6_gemv_a8_dsv41_soa_h4) |m|
                .{ .kd = m, .blk = .{ 256, 1, 1 } }
            else if (mk.v6_gemv_a8_dsv41_soa_u4_c32) |m|
                .{ .kd = m, .blk = .{ 256, 1, 1 } }
            else
                .{ .kd = mk.v6_gemv_a8_dsv41_sk16_h4, .blk = .{ 512, 1, 1 } },
        };
    }

    fn isSoaCoalDesc(self: *const Runner, d: abi.Hix2Hi2V6Desc) bool {
        if (!self.is_metal or self.m1_kernel_override == 1) return false;
        if ((d.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0 or
            (d.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0 or
            d.blk_scale_va != 0 or d.blk_k != 0 or
            d.n_words > 32 or ((d.k_cols >> 4) & 3) != 0 or
            (d.codes_va & 15) != 0) return false;
        return switch (d.uniform_cid) {
            1, 2, 5, 6, 17, 33, 38 => true,
            else => false,
        };
    }

    fn selectM1KernelForDesc(self: *const Runner, rk: *const RankState, desc: abi.Hix2Hi2V6Desc, allow_fast: bool) M1KernelSel {
        const mk = rk.k.metal.?;
        if (allow_fast and self.m1_kernel_override != 1 and
            (desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
            desc.uniform_cid == 23 and desc.blk_k == 0)
        {
            if (mk.v6_gemv_a8_dsv41_p8_r4) |m| return .{ .kd = m, .blk = .{ 128, 1, 1 }, .row_div = 4 };
            if (mk.v6_gemv_a8_dsv41_soa_u4_c32) |m| return .{ .kd = m, .blk = .{ 256, 1, 1 } };
            return .{ .kd = mk.v6_gemv_a8_dsv41_soa_u4, .blk = .{ 128, 1, 1 } };
        }
        if (allow_fast and self.isSoaCoalDesc(desc)) {
            if (mk.v6_gemv_a8_dsv41_soa_coal) |m| return .{ .kd = m, .blk = .{ 256, 1, 1 } };
        }
        return self.selectM1Kernel(rk, allow_fast);
    }

    fn syncRank(self: *Runner, rk: *RankState) !void {
        try self.device.submitBarrier(rk.q, &.{}, rk.sig_ptr);
        self.device.flushQueue(rk.q);
        try self.device.waitSignal(rk.q, rk.sig_ptr, 65_000_000_000);
    }

    fn d7RowsBatch(self: *Runner, bs_opt: ?[]const BatchSlotRef, name: []const u8, layer: usize, pos: usize, rows: usize, stride: usize, buf: hal.GpuBuf, va: u64) !void {
        const native = self.d7_native orelse return;
        if (bs_opt) |bs| {
            for (bs, 0..) |bref, si| {
                if (bref.verify_rows == 0) continue;
                const d7s = bref.d7_slot orelse continue;
                const amount = @as(usize, bref.verify_rows) * stride;
                const ptr = va + si * stride;
                if (ptr < buf.va or ptr - buf.va + amount > buf.size) return error.InvalidArgs;
                try native.captureSlot(d7s, self.ranks[0].q, name, layer, bref.start_pos, ptr, amount, stride);
            }
            return;
        }
        return self.d7Rows(self.d7_active_slot, name, layer, pos, rows, stride, buf, va);
    }

    fn d7Rows(self: *Runner, slot_idx: usize, name: []const u8, layer: usize, pos: usize, rows: usize, stride: usize, buf: hal.GpuBuf, va: u64) !void {
        const native = self.d7_native orelse return;
        if (self.d7_prompt == 0) return;
        const win_base = native.slotWindowBase(slot_idx);
        if (pos + rows <= win_base) return;
        const first = @max(pos, win_base);
        const row_cnt = pos + rows - first;
        const amount = row_cnt * stride;
        const ptr = va + (first - pos) * stride;
        if (first + row_cnt > win_base + @import("d7.zig").CAPTURED_SLOTS or ptr < buf.va or ptr - buf.va + amount > buf.size) return error.InvalidArgs;
        return native.captureSlot(slot_idx, self.ranks[0].q, name, layer, first, ptr, amount, stride);
    }

    pub fn d7Draft(self: *Runner, kv: *KvState, pos: usize, anchor: u32) ![7]u32 {
        return self.d7DraftSlot(self.d7_active_slot, kv, pos, anchor);
    }

    pub fn d7DraftSlot(self: *Runner, slot_idx: usize, kv: *KvState, pos: usize, anchor: u32) ![7]u32 {
        return (try self.d7DraftPrefix(slot_idx, kv, pos, anchor, 0)).ids;
    }

    pub fn d7DraftPrefix(self: *Runner, slot_idx: usize, kv: *KvState, pos: usize, anchor: u32, floor: u8) !@import("d7.zig").Draft {
        // Supports lossless fp16 and near-lossless hi2-8b (lb12, exact FP16 k_pe + S4 sink rows).
        if ((kv.kv_mode != .fp16 and kv.kv_mode != .hi2_8b) or kv.kv_ring_active or self.ranks.len != 4) return error.InvalidD7;
        var globals: [4]u64 = undefined;
        var sinks: [4]u64 = @splat(0);
        const rb: u32 = kv.ranks[0].main_kv_row_bytes;
        const is_rkv = kv.kv_mode == .hi2_8b;
        for (self.ranks, 0..) |*rk, i| {
            const lay = &rk.w.layers[20];
            if (lay.compress_ratio != 1) return error.InvalidD7;
            const slot = lay.kv_source_slot.?;
            const buf = kv.ranks[i].arena.buf;
            const ptr = kv.ranks[i].main_kv_vas[slot];
            if (ptr < buf.va or ptr - buf.va + pos * @as(usize, rb) > buf.size) return error.InvalidD7;
            globals[i] = ptr;
            if (is_rkv) sinks[i] = kv.ranks[i].main_kv_sink_vas[slot];
        }
        try self.syncAll();
        return self.d7_native.?.draftPrefix(
            slot_idx,
            pos,
            anchor,
            globals,
            sinks,
            if (is_rkv) @backingInt(kv.kv_mode) else 0,
            rb,
            if (is_rkv) @intCast(RKV_SINK_ROWS) else 0,
            if (self.fitq2_greedy_order) floor else 0,
        );
    }

    fn ensureLoanPlan(self: *Runner, dst: *[4]?fitq2_experts.KvLoan.Plan, is_scratch: bool, ri: usize, max_bytes: u64) ?*const fitq2_experts.KvLoan.Plan {
        const Loan = fitq2_experts.KvLoan;
        const rk = &self.ranks[ri];
        if (dst[ri] == null) {
            var strides: [40]u32 = undefined;
            for (rk.w.layers, &strides) |*lay, *stride| {
                if (lay.experts != .fitq2) return null;
                stride.* = (lay.experts.fitq2.packed_loan orelse return null).stride;
            }
            // Strict precedence (KV slots): explicit HIX2_DS41_FITQ2_KV_PAGES_{0,3} > profile-weighted > uniform.
            const uniform_default = Loan.Plan.init(&strides, max_bytes);
            const digits = if (is_scratch) null else switch (ri) {
                0 => util.env.getSlice(util.env.Names.ds41_fitq2_kv_pages_0),
                3 => util.env.getSlice(util.env.Names.ds41_fitq2_kv_pages_3),
                else => null,
            };
            const mode_tag: []const u8 = if (digits != null)
                "custom"
            else if (rk.w.fitq2_kv_cold_weights != null)
                "weighted"
            else
                "uniform";
            const plan = if (digits) |spec| Loan.Plan.custom(&strides, uniform_default.used, spec) orelse {
                std.debug.print("[fitq2-kv-loan] refused invalid page plan for rank {d}\n", .{ri});
                return null;
            } else if (rk.w.fitq2_kv_cold_weights) |*cw|
                Loan.Plan.initWeighted(&strides, max_bytes, cw)
            else
                uniform_default;
            if (plan.total == 0) return null;
            if (!is_scratch) {
                std.debug.print("[fitq2-kv-loan] rank={d} mode={s} context_pages={d} context_bytes={d} per_layer={any}\n", .{ ri, mode_tag, plan.total, plan.used, plan.pages });
            }
            dst[ri] = plan;
        }
        return &dst[ri].?;
    }

    /// Idle tail of the spanned residual arena (`span_res_va[1..span_cap)`).
    /// Slot 0 backs single-chunk `res_va` during decode; slots `1..span_cap` are
    /// overwritten from layer-0 embeddings whenever `forwardSpanStepOpts` runs.
    fn scratchLoanRange(self: *const Runner, rank: usize) ?struct { va: u64, bytes: u64 } {
        if (rank >= self.ranks.len) return null;
        const rk = &self.ranks[rank];
        if (rk.span_cap < 2 or rk.span_res_va == 0 or rk.span_sub_res_bytes == 0) return null;
        const idle_slots: u64 = @intCast(rk.span_cap - 1);
        const bytes: u64 = idle_slots * @as(u64, rk.span_sub_res_bytes);
        return .{ .va = rk.span_res_va + rk.span_sub_res_bytes, .bytes = bytes };
    }

    /// Lend idle spanned prompt-arena tail into an unused `KvLoan` slot during decode,
    /// using its own independent `fitq2_scratch_plans` (up to `KvLoan.max_pages` per
    /// layer) so KV contexts stay unaffected at their smaller footprint.
    pub fn lendScratchLoan(self: *Runner) bool {
        const Loan = fitq2_experts.KvLoan;
        if (self.fitq2_scratch_loan_slot != null) return true;
        if (self.ranks.len != 4 or self.is_metal or Loan.configured() == 0) return false;
        const slot = Loan.Leases.findFree(self.fitq2_kv_leases[0..4]) orelse return false;
        var vas: [4]u64 = @splat(0);
        var plan0_pages: u32 = 0;
        var range0_bytes: u64 = 0;
        for (self.ranks, 0..) |*rk, ri| {
            const stage = rk.fitq2_decode_stage orelse return false;
            if (!stage.canLendKv() or rk.w.layers.len != 40) return false;
            const range = self.scratchLoanRange(ri) orelse return false;
            const plan = self.ensureLoanPlan(&self.fitq2_scratch_plans, true, ri, range.bytes) orelse return false;
            if (plan.used > range.bytes) return false;
            vas[ri] = range.va;
            if (ri == 0) {
                plan0_pages = plan.total;
                range0_bytes = range.bytes;
            }
        }
        for (self.fitq2_kv_leases[0..4], 0..) |*leases, ri| leases.lend(slot, vas[ri]);
        self.fitq2_scratch_loan_slot = slot;
        if (!self.fitq2_scratch_loan_logged) {
            std.debug.print("[fitq2-scratch-loan] slot={d} arena_bytes={d} used_bytes={d} pages={d}\n", .{
                slot, range0_bytes, self.fitq2_scratch_plans[0].?.used, plan0_pages,
            });
            self.fitq2_scratch_loan_logged = true;
        }
        return true;
    }

    /// Reclaim the lent prompt-arena tail before any spanned prefill overwrites it.
    /// No zero-fill is needed because `forwardSpanStepOpts` rewrites layer-0 inputs.
    pub fn reclaimScratchLoan(self: *Runner) !void {
        const slot = self.fitq2_scratch_loan_slot orelse return;
        self.fitq2_scratch_loan_slot = null;
        for (self.fitq2_kv_leases[0..4]) |*leases| leases.reclaim(slot);
        try self.syncAll();
    }

    /// Lend the history rows of an idle context to the adaptive expert cache.
    /// The caller must have dropped the conversation first. Returns false when
    /// this build, model or layout cannot use the pages.
    pub fn lendKv(self: *Runner, kv: *KvState, context: usize) bool {
        const Loan = fitq2_experts.KvLoan;
        if (kv.lent) return true;
        if (self.ranks.len != 4 or kv.n_ranks != 4 or self.is_metal or (kv.kv_mode != .fp16 and kv.kv_mode != .hi2_8b) or kv.kv_ring_active or context >= Loan.max_contexts) return false;
        for (self.ranks, 0..) |*rk, ri| {
            const stage = rk.fitq2_decode_stage orelse return false;
            if (!stage.canLendKv() or rk.w.layers.len != 40) return false;
            const plan = self.ensureLoanPlan(&self.fitq2_kv_plans, false, ri, kv.loanRange(ri).bytes) orelse return false;
            if (plan.used > kv.loanRange(ri).bytes) return false;
        }
        if (self.fitq2_scratch_loan_slot == context) {
            self.reclaimScratchLoan() catch return false;
        }
        for (self.fitq2_kv_leases[0..4], 0..) |*leases, ri| leases.lend(context, kv.loanRange(ri).va);
        kv.lent = true;
        return true;
    }

    /// Take a lent context back. Waits for work that may still read the
    /// experts, then clears the rows so none of their bytes look like history.
    pub fn reclaimKv(self: *Runner, kv: *KvState, context: usize) !void {
        if (!kv.lent) return;
        for (self.fitq2_kv_leases[0..4]) |*leases| leases.reclaim(context);
        try self.syncAll();
        for (self.ranks, 0..) |*rk, ri| {
            try rk.fitq2_decode_stage.?.zero(self.device, rk.q, kv.loanRange(ri).va, self.fitq2_kv_plans[ri].?.used);
        }
        try self.syncAll();
        // Only now may a forward use the context. On an error above it stays refused.
        kv.lent = false;
    }

    fn kvPages(self: *const Runner, rank: usize, layer: usize) ?fitq2_experts.DecodeStage.KvPages {
        if (rank >= 4 or layer >= 40) return null;
        const leases = &self.fitq2_kv_leases[rank];
        if (!leases.any()) return null;
        var out: fitq2_experts.DecodeStage.KvPages = .{ .va = @splat(0), .generation = leases.generation, .pages = @splat(0) };
        var any_active = false;
        for (leases.base, &out.va, &out.pages, 0..) |base, *va, *pg, slot| {
            if (base == 0) continue;
            const slot_plan = if (self.fitq2_scratch_loan_slot == slot)
                &(self.fitq2_scratch_plans[rank] orelse continue)
            else
                &(self.fitq2_kv_plans[rank] orelse continue);
            if (slot_plan.pages[layer] == 0) continue;
            va.* = base + slot_plan.offsets[layer];
            pg.* = slot_plan.pages[layer];
            any_active = true;
        }
        return if (any_active) out else null;
    }

    pub fn syncAll(self: *Runner) !void {
        for (self.ranks) |*rk| {
            try self.device.submitBarrier(rk.q, &.{}, rk.sig_ptr);
            self.device.flushQueue(rk.q);
        }
        for (self.ranks) |*rk| {
            try self.device.waitSignal(rk.q, rk.sig_ptr, 65_000_000_000);
        }
        if (self.tp_group) |*tp| try tp.checkAbort();
    }

    const Fitq2CpuTailState = struct {
        const MAX_RANKS: usize = abi.HIX2_TP_MAX_WORLD;
        const MAX_M: usize = 8;
        const MAX_PAIRS: usize = 48;

        pool: *cpu_tail_mod.ThreadPool,
        vt: *const cpu_isa_mod.KernelVTable,
        active_isa: cpu_isa_mod.CpuIsa,
        ws: cold_expert_v7.ColdExpertV7Workspace,
        splitter: hybrid_deque_mod.HybriMoEDynamicSplitter,
        auto_disabled: bool = false,
        max_ranks: usize,
        hidden: usize,
        inter: usize,
        h_blk: usize,
        norm_f16: []u16,
        norm_f32: []f32,
        preq_x_i8: []i8,
        preq_x_sc: []f32,
        preq_x_sum: []i32,
        quant_tmp: []f32,
        out_f16: []u16,
        gpu_done_sigs: [MAX_RANKS]?hal.Signal = @splat(null),
        total_layers: u64 = 0,
        total_resident_exp: u64 = 0,
        total_loan_hit_exp: u64 = 0,
        total_gpu_cold_exp: u64 = 0,
        total_cpu_cold_exp: u64 = 0,
        total_cpu_pairs: u64 = 0,
        total_cpu_stragglers: u64 = 0,
        total_cpu_ns: u64 = 0,
        total_sync1_ns: u64 = 0,
        total_d2h_ns: u64 = 0,
        total_sync2_ns: u64 = 0,
        total_h2d_ns: u64 = 0,
        total_total_ns: u64 = 0,
        skip_no_page: u64 = 0,
        skip_no_slab_flag: u64 = 0,
        skip_null_slab: u64 = 0,
        skip_code: u64 = 0,
        skip_rot: u64 = 0,
        skip_bounds: u64 = 0,

        fn fitq2CodeFromAbi(code: u32) ?cold_expert_v7.Fitq2Code {
            if (code < abi.HIX2_FITQ_CODE_V2_BASE or code > abi.HIX2_FITQ_CODE_V2_PLAIN8) return null;
            return @fromBackingInt(@intCast(@as(u8, @intCast(code - abi.HIX2_FITQ_CODE_V2_BASE))));
        }

        fn rangeInSlab(slab_len: usize, rel: u64, len: usize) bool {
            const off = std.math.cast(usize, rel) orelse return false;
            return off <= slab_len and len <= slab_len - off;
        }

        fn sliceMetaInBounds(slab_len: usize, m: anytype, code: cold_expert_v7.Fitq2Code, rows: usize, cols: usize) bool {
            const codes_bytes: usize = if (code == .plain8)
                std.math.mul(usize, rows, cols) catch return false
            else blk: {
                if ((rows % cold_expert_v7.TILE_H) != 0 or (cols % cold_expert_v7.TILE_W) != 0) return false;
                const n_rt = rows / cold_expert_v7.TILE_H;
                const n_kt = cols / cold_expert_v7.TILE_W;
                const tiles = std.math.mul(usize, n_rt, n_kt) catch return false;
                break :blk std.math.mul(usize, tiles, @as(usize, code.spec().W) * 4) catch return false;
            };
            if (!rangeInSlab(slab_len, m.codes_rel, codes_bytes)) return false;
            const rs_bytes = std.math.mul(usize, rows, @sizeOf(f32)) catch return false;
            if ((m.row_scale_rel & 3) != 0 or !rangeInSlab(slab_len, m.row_scale_rel, rs_bytes)) return false;
            if (m.fitq_sign_in_copy_len > 0) {
                if ((m.fitq_sign_in_rel & 3) != 0 or !rangeInSlab(slab_len, m.fitq_sign_in_rel, m.fitq_sign_in_copy_len)) return false;
            }
            if (m.fitq_out_signs_copy_len > 0) {
                if ((m.fitq_out_signs_rel & 3) != 0 or !rangeInSlab(slab_len, m.fitq_out_signs_rel, m.fitq_out_signs_copy_len)) return false;
            }
            return true;
        }

        fn init(allocator: std.mem.Allocator, device: hal.DeviceHAL, dev_indices: []const u32, hidden: usize, inter: usize, top_k: usize) !?*Fitq2CpuTailState {
            _ = top_k;
            const n_ranks = dev_indices.len;
            const cfg = cpu_tail_mod.Hix2CpuTailConfig.fromEnv(@intCast(n_ranks));
            const phys = try cpu_tail_mod.discoverPhysicalCoreCpus(allocator);
            defer allocator.free(phys);
            const active_isa = cpu_isa_mod.resolveIsa(cfg.isa_override) catch .scalar;
            const avail_cores = phys.len -| cfg.reserved_cores;
            if (hybrid_deque_mod.HybriMoEDynamicSplitter.shouldAutoDisable(avail_cores, active_isa == .scalar, cfg.threads > 0)) {
                std.debug.print(
                    "[dsv41-cpu-tail] auto-disabled (avail_cores={d} isa={s})\n",
                    .{ avail_cores, @tagName(active_isa) },
                );
                return null;
            }
            const auto_t: u32 = @intCast(@min(avail_cores, cpu_tail_mod.MAX_WORKERS_CAP));
            const req_t: u32 = if (cfg.threads > 0) cfg.threads else auto_t;
            const plan = cpu_tail_mod.planWorkerCoreBudget(phys, req_t, cfg.reserved_cores, cfg.cpu0);
            const vt = cpu_isa_mod.vtableFor(active_isa);

            const st = try allocator.create(Fitq2CpuTailState);
            errdefer allocator.destroy(st);
            const pool = try cpu_tail_mod.ThreadPool.init(allocator, plan.worker_count);
            errdefer pool.deinit();
            var ws = try cold_expert_v7.ColdExpertV7Workspace.init(allocator, n_ranks * MAX_M, n_ranks * MAX_PAIRS, hidden, inter);
            errdefer ws.deinit();

            const h_blk = hidden / cold_expert_v7.FITQ2_A8_BLOCK_SIZE;
            const norm_f16 = try allocator.alloc(u16, MAX_M * hidden);
            errdefer allocator.free(norm_f16);
            const norm_f32 = try allocator.alloc(f32, MAX_M * hidden);
            errdefer allocator.free(norm_f32);
            const preq_x_i8 = try allocator.alloc(i8, n_ranks * MAX_M * hidden);
            errdefer allocator.free(preq_x_i8);
            const preq_x_sc = try allocator.alloc(f32, n_ranks * MAX_M * h_blk);
            errdefer allocator.free(preq_x_sc);
            const preq_x_sum = try allocator.alloc(i32, n_ranks * MAX_M * h_blk);
            errdefer allocator.free(preq_x_sum);
            const quant_tmp = try allocator.alloc(f32, hidden);
            errdefer allocator.free(quant_tmp);
            const out_f16 = try allocator.alloc(u16, n_ranks * MAX_PAIRS * hidden);
            errdefer allocator.free(out_f16);

            var gpu_done_sigs: [MAX_RANKS]?hal.Signal = @splat(null);
            errdefer for (dev_indices, 0..) |di, ri| {
                if (gpu_done_sigs[ri]) |sig| device.freeSignal(di, sig);
            };
            for (dev_indices, 0..) |di, ri| {
                gpu_done_sigs[ri] = device.allocSignal(di) catch null;
            }

            st.* = .{
                .pool = pool,
                .vt = vt,
                .active_isa = active_isa,
                .ws = ws,
                .splitter = hybrid_deque_mod.HybriMoEDynamicSplitter.initNeutral(),
                .max_ranks = n_ranks,
                .hidden = hidden,
                .inter = inter,
                .h_blk = h_blk,
                .norm_f16 = norm_f16,
                .norm_f32 = norm_f32,
                .preq_x_i8 = preq_x_i8,
                .preq_x_sc = preq_x_sc,
                .preq_x_sum = preq_x_sum,
                .quant_tmp = quant_tmp,
                .out_f16 = out_f16,
                .gpu_done_sigs = gpu_done_sigs,
            };
            std.debug.print(
                "[dsv41-cpu-tail] enabled threads={d} phys={d} isa={s} h={d} inter={d} init_f_cpu={d:.2} (closed-loop auto-tuned)\n",
                .{ plan.worker_count, phys.len, @tagName(active_isa), hidden, inter, st.splitter.last_cpu_fraction },
            );
            return st;
        }

        fn deinit(self: *Fitq2CpuTailState, allocator: std.mem.Allocator, device: hal.DeviceHAL, dev_indices: []const u32) void {
            for (dev_indices, 0..) |di, ri| {
                if (self.gpu_done_sigs[ri]) |sig| {
                    device.freeSignal(di, sig);
                    self.gpu_done_sigs[ri] = null;
                }
            }
            allocator.free(self.out_f16);
            allocator.free(self.quant_tmp);
            allocator.free(self.preq_x_sum);
            allocator.free(self.preq_x_sc);
            allocator.free(self.preq_x_i8);
            allocator.free(self.norm_f32);
            allocator.free(self.norm_f16);
            self.ws.deinit();
            self.pool.deinit();
            allocator.destroy(self);
        }

        fn printSummary(self: *const Fitq2CpuTailState) void {
            if (self.total_layers == 0) return;
            const n = @as(f64, @floatFromInt(self.total_layers));
            const avg_cpu_ms = (@as(f64, @floatFromInt(self.total_cpu_ns)) / 1e6) / n;
            const avg_s1_ms = (@as(f64, @floatFromInt(self.total_sync1_ns)) / 1e6) / n;
            const avg_d2h_ms = (@as(f64, @floatFromInt(self.total_d2h_ns)) / 1e6) / n;
            const avg_s2_ms = (@as(f64, @floatFromInt(self.total_sync2_ns)) / 1e6) / n;
            const avg_h2d_ms = (@as(f64, @floatFromInt(self.total_h2d_ns)) / 1e6) / n;
            const avg_tot_ms = (@as(f64, @floatFromInt(self.total_total_ns)) / 1e6) / n;
            std.debug.print(
                "[dsv41-cpu-tail] summary layers={d} res_exp={d} loan_hit_exp={d} gpu_cold_exp={d} cpu_cold_exp={d} cpu_pairs={d} strag={d} avg_s1_ms={d:.3} avg_d2h_ms={d:.3} avg_cpu_ms={d:.3} avg_s2_ms={d:.3} avg_h2d_ms={d:.3} avg_layer_ms={d:.3} f_cpu={d:.3} auto_disabled={} skips(page={d},slab={d},null={d},code={d},rot={d},bnd={d})\n",
                .{
                    self.total_layers,       self.total_resident_exp,         self.total_loan_hit_exp,   self.total_gpu_cold_exp,
                    self.total_cpu_cold_exp, self.total_cpu_pairs,            self.total_cpu_stragglers, avg_s1_ms,
                    avg_d2h_ms,              avg_cpu_ms,                      avg_s2_ms,                 avg_h2d_ms,
                    avg_tot_ms,              self.splitter.last_cpu_fraction, self.auto_disabled,        self.skip_no_page,
                    self.skip_no_slab_flag,  self.skip_null_slab,             self.skip_code,            self.skip_rot,
                    self.skip_bounds,
                },
            );
        }
    };

    fn executeFitq2HybridCpuTailLayer(
        self: *Runner,
        li: usize,
        m_tokens: u32,
        tk: u32,
        h: u32,
        clamp_lim: f32,
        ne: u32,
        pairs: u32,
    ) !void {
        const st = self.fitq2_cpu_tail.?;
        const t_layer0 = util.common.nowNs();
        const MAX_R = Fitq2CpuTailState.MAX_RANKS;
        const MAX_P = Fitq2CpuTailState.MAX_PAIRS;
        const MAX_M = Fitq2CpuTailState.MAX_M;
        const h_us: usize = h;
        const p_us: usize = pairs;
        const m_us: usize = m_tokens;

        // Ensure router IDs, weights, and norm_out are finalized on GPU before host split.
        try self.syncAll();
        const t_after_s1 = util.common.nowNs();
        st.total_sync1_ns += @intCast(@max(@as(i128, 0), t_after_s1 - t_layer0));
        try self.device.copyD2H(std.mem.sliceAsBytes(self.host_rids[0..p_us]), self.ranks[0].scratch_arena.buf, self.ranks[0].eids_s.offset);
        try self.device.copyD2H(std.mem.sliceAsBytes(self.host_wts[0..p_us]), self.ranks[0].scratch_arena.buf, self.ranks[0].eweights_s.offset);
        const norm_off = self.ranks[0].norm_out_va - self.ranks[0].scratch_arena.buf.va;
        try self.device.copyD2H(std.mem.sliceAsBytes(st.norm_f16[0 .. m_us * h_us]), self.ranks[0].scratch_arena.buf, norm_off);
        const t_after_d2h = util.common.nowNs();
        st.total_d2h_ns += @intCast(@max(@as(i128, 0), t_after_d2h - t_after_s1));

        const ColdEntry = struct {
            local_eid: u32,
            page_id: u32,
            m_count: u8,
            toks: [cold_expert_v7.MAX_FITQ2_GROUP_TOKENS]u16 = @splat(0),
            pids: [cold_expert_v7.MAX_FITQ2_GROUP_TOKENS]u16 = @splat(0),
        };

        var gpu_rids: [MAX_R][MAX_P]u32 = @splat(@splat(abi.HIX2_MOE_SKIP_EID));
        var gpu_wts: [MAX_R][MAX_P]f32 = @splat(@splat(0.0));
        var rank_gpu_cold: [MAX_R]usize = @splat(0);
        var rank_has_cpu: [MAX_R]bool = @splat(false);

        var cpu_jobs_buf: [MAX_R * MAX_P]cold_expert_v7.Fitq2GroupedExpertJob = undefined;
        var cpu_job_count: usize = 0;
        var cur_scratch: u32 = 0;

        const CpuPairRef = struct { ri: u8, pid: u16 };
        var cpu_pairs_buf: [MAX_R * MAX_P]CpuPairRef = undefined;
        var cpu_pair_count: usize = 0;

        for (self.ranks, 0..) |*rk, ri| {
            const bank = rk.w.layers[li].experts.fitq2;
            const pager = rk.w.fitq2_pager.?;
            const is_ep = bank.ep_world > 1;
            const ep_w = bank.ep_world;
            const ep_r = bank.ep_rank;

            // Read active LoanCache (+ KvLoan) VRAM hits so CPU tail never steals HBM2-cached experts.
            // Both `adaptive_loan_prepare` and `frequency_prepare` share `adaptive_loan_generation` tags.
            var loan_hit_mask: [8]u64 = @splat(0);
            if (self.fitq2_adaptive_loan) {
                if (rk.fitq2_decode_stage) |stage| {
                    if (pager.idlePrefillBank()) |loan| {
                        const preserve = self.fitq2_preserve_hot and self.ranks.len == 4 and
                            self.device.gfxTarget(rk.dev_idx) == hal.parseGfxTarget("gfx1030") and
                            !self.fitq2_frequency and bank.packed_loan != null and
                            bank.packed_loan.?.untouched(loan.slot_bytes, bank.n_experts_local);
                        const expected_gen: u64 = if (preserve) (@as(u64, 1) << 45) else loan.generation;
                        stage.readLoanCachedMask(self.device, rk.scratch_arena.buf, bank.loan_cache_layer, expected_gen, self.kvPages(ri, li), &loan_hit_mask) catch {};
                    }
                }
            }

            var cold_list: [MAX_P]ColdEntry = undefined;
            var cold_len: usize = 0;

            for (0..p_us) |pi| {
                const raw_id = self.host_rids[pi];
                if (raw_id < 0) continue;
                const geid: u32 = @as(u32, @intCast(raw_id)) % ne;
                if (is_ep and (geid % ep_w) != ep_r) continue;
                const local_eid: u32 = if (is_ep) (geid / ep_w) else geid;
                if (local_eid >= bank.n_experts_local) continue;

                // Both GPU and CPU pairs stay weighted in wave_eweights_va for exact moe_accum.
                gpu_wts[ri][pi] = self.host_wts[pi];
                gpu_rids[ri][pi] = local_eid;

                if (bank.host_page_ids.len <= local_eid) {
                    st.skip_no_page += 1;
                    continue;
                }
                const page_id = bank.host_page_ids[local_eid];
                if (pager.isExpertResidentInVram(li, page_id)) {
                    st.total_resident_exp += 1;
                    continue;
                }
                if (fitq2_experts.DecodeStage.isHitInMask(&loan_hit_mask, local_eid)) {
                    st.total_loan_hit_exp += 1;
                    continue;
                }
                if (!pager.hasExpertHostRamSlab(li, page_id)) {
                    st.skip_no_slab_flag += 1;
                    continue;
                }
                const slab = pager.getExpertRamSlabSlice(li, page_id) orelse {
                    st.skip_null_slab += 1;
                    continue;
                };
                const meta = pager.getExpertMeta(li, page_id);
                const c13 = Fitq2CpuTailState.fitq2CodeFromAbi(meta.w13.fitq_code) orelse {
                    st.skip_code += 1;
                    continue;
                };
                const c2 = Fitq2CpuTailState.fitq2CodeFromAbi(meta.w2.fitq_code) orelse {
                    st.skip_code += 1;
                    continue;
                };
                if (meta.w13.rot_in > 128 or meta.w13.rot_out > 128 or meta.w2.rot_in > 128 or meta.w2.rot_out > 128) {
                    st.skip_rot += 1;
                    continue;
                }
                if (!Fitq2CpuTailState.sliceMetaInBounds(slab.len, meta.w13, c13, 2 * st.inter, st.hidden) or
                    !Fitq2CpuTailState.sliceMetaInBounds(slab.len, meta.w2, c2, st.hidden, st.inter))
                {
                    st.skip_bounds += 1;
                    continue;
                }

                var found_idx: ?usize = null;
                for (0..cold_len) |ci| {
                    if (cold_list[ci].local_eid == local_eid) {
                        found_idx = ci;
                        break;
                    }
                }
                if (found_idx) |ci| {
                    const slot = cold_list[ci].m_count;
                    if (slot < cold_expert_v7.MAX_FITQ2_GROUP_TOKENS) {
                        cold_list[ci].toks[slot] = @intCast(pi / tk);
                        cold_list[ci].pids[slot] = @intCast(pi);
                        cold_list[ci].m_count += 1;
                    }
                } else {
                    cold_list[cold_len] = .{
                        .local_eid = local_eid,
                        .page_id = page_id,
                        .m_count = 1,
                    };
                    cold_list[cold_len].toks[0] = @intCast(pi / tk);
                    cold_list[cold_len].pids[0] = @intCast(pi);
                    cold_len += 1;
                }
            }

            // Sort cold experts descending by m_count so high-M experts stay on GPU (best DMA amortization)
            // and low-M tail experts go to CPU.
            var i: usize = 1;
            while (i < cold_len) : (i += 1) {
                const key = cold_list[i];
                var j: usize = i;
                while (j > 0 and (cold_list[j - 1].m_count < key.m_count or
                    (cold_list[j - 1].m_count == key.m_count and cold_list[j - 1].local_eid > key.local_eid))) : (j -= 1)
                {
                    cold_list[j] = cold_list[j - 1];
                }
                cold_list[j] = key;
            }

            const n_cpu = if (st.auto_disabled) 0 else st.splitter.recommendClosedLoopCpuCount(cold_len);
            if (!st.auto_disabled and st.splitter.shouldAutoDisableFromObservations(6)) {
                st.auto_disabled = true;
                std.debug.print("[dsv41-cpu-tail] closed-loop auto-disabled (f_cpu={d:.3} after {d} obs); restoring GPU overlap\n", .{ st.splitter.last_cpu_fraction, st.splitter.observations });
            }
            const eff_cpu = if (st.auto_disabled) 0 else n_cpu;
            const n_gpu_cold = cold_len - eff_cpu;
            rank_gpu_cold[ri] = n_gpu_cold;
            st.total_gpu_cold_exp += n_gpu_cold;
            st.total_cpu_cold_exp += eff_cpu;

            for (n_gpu_cold..cold_len) |ci| {
                const ce = cold_list[ci];
                const slab = pager.getExpertRamSlabSlice(li, ce.page_id).?;
                const meta = pager.getExpertMeta(li, ce.page_id);
                const c13 = Fitq2CpuTailState.fitq2CodeFromAbi(meta.w13.fitq_code).?;
                const c2 = Fitq2CpuTailState.fitq2CodeFromAbi(meta.w2.fitq_code).?;

                const w13_in_signs: ?[*]const u32 = if (bank.gate_up_sign_host.len > 0)
                    @ptrCast(@alignCast(bank.gate_up_sign_host.ptr))
                else if (meta.w13.fitq_sign_in_copy_len > 0)
                    @ptrCast(@alignCast(slab.ptr + meta.w13.fitq_sign_in_rel))
                else
                    null;
                const w13_out_signs: ?[*]const u32 = if (meta.w13.fitq_out_signs_copy_len > 0)
                    @ptrCast(@alignCast(slab.ptr + meta.w13.fitq_out_signs_rel))
                else
                    null;
                const w2_in_signs: ?[*]const u32 = if (meta.w2.fitq_sign_in_copy_len > 0)
                    @ptrCast(@alignCast(slab.ptr + meta.w2.fitq_sign_in_rel))
                else
                    null;
                const w2_out_signs: ?[*]const u32 = if (meta.w2.fitq_out_signs_copy_len > 0)
                    @ptrCast(@alignCast(slab.ptr + meta.w2.fitq_out_signs_rel))
                else
                    null;

                var job = cold_expert_v7.Fitq2GroupedExpertJob{
                    .w13 = .{
                        .code = c13,
                        .qdata = slab.ptr + meta.w13.codes_rel,
                        .s_row = @ptrCast(@alignCast(slab.ptr + meta.w13.row_scale_rel)),
                        .sign_in_words = w13_in_signs,
                        .out_sign_words = w13_out_signs,
                        .rot_in = @intCast(meta.w13.rot_in),
                        .rot_out = @intCast(meta.w13.rot_out),
                        .rows = 2 * st.inter,
                        .cols = st.hidden,
                    },
                    .w2 = .{
                        .code = c2,
                        .qdata = slab.ptr + meta.w2.codes_rel,
                        .s_row = @ptrCast(@alignCast(slab.ptr + meta.w2.row_scale_rel)),
                        .sign_in_words = w2_in_signs,
                        .out_sign_words = w2_out_signs,
                        .rot_in = @intCast(meta.w2.rot_in),
                        .rot_out = @intCast(meta.w2.rot_out),
                        .rows = st.hidden,
                        .cols = st.inter,
                    },
                    .n_tok = ce.m_count,
                    .row_off_gate = 0,
                    .row_off_up = @intCast(st.inter),
                    .swiglu_limit = clamp_lim,
                    .scratch_base = cur_scratch,
                };
                cur_scratch += ce.m_count;
                for (0..ce.m_count) |t| {
                    const pid = ce.pids[t];
                    gpu_rids[ri][pid] = abi.HIX2_MOE_SKIP_EID;
                    job.tok_idx[t] = @intCast(ri * MAX_M + ce.toks[t]);
                    job.out_slot[t] = @intCast(ri * MAX_P + pid);
                    cpu_pairs_buf[cpu_pair_count] = .{ .ri = @intCast(ri), .pid = pid };
                    cpu_pair_count += 1;
                }
                cpu_jobs_buf[cpu_job_count] = job;
                cpu_job_count += 1;
                rank_has_cpu[ri] = true;
            }

            const wave_eids_off = rk.wave_eids_va - rk.scratch_arena.buf.va;
            const wave_wts_off = rk.wave_eweights_va - rk.scratch_arena.buf.va;
            try self.device.copyH2D(rk.scratch_arena.buf, wave_eids_off, std.mem.sliceAsBytes(gpu_rids[ri][0..p_us]));
            try self.device.copyH2D(rk.scratch_arena.buf, wave_wts_off, std.mem.sliceAsBytes(gpu_wts[ri][0..p_us]));
        }

        // Launch ALL ranks first (DMA of remaining GPU-cold experts + resident/LoanCache MoE),
        // keeping active LoanCache/KvLoan/preserve_hot/frequency options intact.
        const t_gpu_launch = util.common.nowNs();
        var layer_gpu_cold_total: usize = 0;
        for (self.ranks, 0..) |*rk, ri| {
            layer_gpu_cold_total += rank_gpu_cold[ri];
            const lay = &rk.w.layers[li];
            var bank = lay.experts.fitq2;
            var staged_bank: ?fitq2_experts.Bank = null;
            if (rk.fitq2_decode_stage) |stage| {
                const pager = rk.w.fitq2_pager.?;
                if (pager.idlePrefillBank()) |loan| {
                    const preserve = self.fitq2_preserve_hot and self.ranks.len == 4 and
                        self.device.gfxTarget(rk.dev_idx) == hal.parseGfxTarget("gfx1030") and
                        self.fitq2_adaptive_loan and !self.fitq2_frequency and bank.packed_loan != null and
                        bank.packed_loan.?.untouched(loan.slot_bytes, bank.n_experts_local);
                    const stage_opts = fitq2_experts.gateDecodeStageOptions(.{
                        .min_uses = self.fitq2_stage_min_uses,
                        .mask_copy = self.fitq2_mask_copy,
                        .copy_blocks = if (self.ranks.len == 4 and self.device.gfxTarget(rk.dev_idx) == hal.parseGfxTarget("gfx1030")) self.fitq2_copy_blocks else 16,
                        .pipelined_copy = self.fitq2_pipelined_copy,
                        .gate_first = false,
                        .limit_gate = self.fitq2_limit_gate,
                        .verify_pipe = false,
                        .adaptive_loan = self.fitq2_adaptive_loan,
                        .preserve_hot = preserve,
                        .kv_pages = self.kvPages(ri, li),
                        .frequency = self.fitq2_frequency and self.fitq2_adaptive_loan and self.ranks.len == 4 and self.device.gfxTarget(rk.dev_idx) == hal.parseGfxTarget("gfx1030"),
                    }, 0, 1, self.pollFitq2EvDelta());
                    staged_bank = try stage.submitWithOptions(self.device, rk.q, bank, loan, rk.wave_eids_va, pairs, stage_opts, null, null);
                    if (stage.wouldClobberLoanCache(pairs, loan.slots, bank.loan_cache_layer)) {
                        pager.invalidatePrefillBankLoanCache();
                    }
                    bank = staged_bank.?;
                }
            }
            try self.submitRdnaRoutedMoeDispatch(rk, lay, m_tokens, tk, rk.w.tp_plan.moe_inter_local, h, clamp_lim, rk.wave_eids_va, bank.n_experts_local, pairs, false, staged_bank);
            if (cpu_job_count > 0) {
                if (st.gpu_done_sigs[ri]) |*sig| {
                    try self.device.submitBarrierEx(rk.q, &.{}, sig, .{ .flush_doorbell = true });
                    continue;
                }
            }
            self.device.flushQueue(rk.q);
        }

        // Concurrently evaluate ALL 4 ranks' CPU-assigned cold experts in ONE shared ThreadPool.
        var layer_cpu_ns: u64 = 0;
        if (cpu_job_count > 0) {
            const t_cpu0 = util.common.nowNs();
            for (0..(m_us * h_us)) |idx| {
                st.norm_f32[idx] = @floatCast(@as(f16, @bitCast(st.norm_f16[idx])));
            }
            for (self.ranks, 0..) |*rk, ri| {
                if (!rank_has_cpu[ri]) continue;
                const bank = rk.w.layers[li].experts.fitq2;
                const sign_words: ?[*]const u32 = if (bank.gate_up_sign_host.len > 0)
                    @ptrCast(@alignCast(bank.gate_up_sign_host.ptr))
                else
                    null;
                const rot_in: u16 = @intCast(bank.gate_up_rot_in);
                for (0..m_us) |m| {
                    const base_tok = ri * MAX_M + m;
                    cold_expert_v7.quantizeA8Blk128(
                        st.vt,
                        st.norm_f32[m * h_us ..][0..h_us],
                        sign_words,
                        rot_in,
                        st.preq_x_i8[base_tok * h_us ..][0..h_us],
                        st.preq_x_sc[base_tok * st.h_blk ..][0..st.h_blk],
                        st.preq_x_sum[base_tok * st.h_blk ..][0..st.h_blk],
                        st.quant_tmp[0..h_us],
                    );
                }
            }
            cold_expert_v7.computeColdExpertsFitq2GroupedBatch(
                st.pool,
                st.vt,
                st.active_isa,
                &st.ws,
                st.preq_x_i8.ptr,
                st.preq_x_sc.ptr,
                st.preq_x_sum.ptr,
                cpu_jobs_buf[0..cpu_job_count],
                st.out_f16.ptr,
                h_us,
                h_us,
                st.inter,
                true,
            );
            layer_cpu_ns = @intCast(@max(@as(i128, 0), util.common.nowNs() - t_cpu0));
            st.total_cpu_ns += layer_cpu_ns;
        }

        // Wait for GPU resident + GPU-cold work ONLY when CPU pairs must be merged back into routed_out_va.
        if (cpu_job_count > 0) {
            // Poll hardware completion signals BEFORE syncAll() so sync overhead never masks a CPU straggler.
            var all_gpu_done = true;
            for (self.ranks, 0..) |_, ri| {
                if (st.gpu_done_sigs[ri]) |*sig| {
                    if (!self.device.pollSignal(sig)) {
                        all_gpu_done = false;
                        break;
                    }
                } else {
                    all_gpu_done = false;
                    break;
                }
            }
            const t_sync0 = util.common.nowNs();
            try self.syncAll();
            const t_after_sync = util.common.nowNs();
            const gpu_wait_ns: u64 = @intCast(@max(@as(i128, 0), t_after_sync - t_sync0));
            const gpu_total_ns: u64 = @intCast(@max(@as(i128, 0), t_after_sync - t_gpu_launch));
            st.total_sync2_ns += gpu_wait_ns;
            const cpu_was_straggler = all_gpu_done;
            if (cpu_was_straggler) st.total_cpu_stragglers += 1;
            st.splitter.observeOverlapBalance(layer_cpu_ns, cpu_job_count, gpu_total_ns, layer_gpu_cold_total, cpu_was_straggler);
            if (!st.auto_disabled and st.splitter.shouldAutoDisableFromObservations(6)) {
                st.auto_disabled = true;
                std.debug.print("[dsv41-cpu-tail] closed-loop auto-disabled (f_cpu={d:.3} after {d} obs); restoring GPU overlap\n", .{ st.splitter.last_cpu_fraction, st.splitter.observations });
            }
            const t_h2d0 = util.common.nowNs();
            for (cpu_pairs_buf[0..cpu_pair_count]) |cp| {
                const rk = &self.ranks[cp.ri];
                const dst_off = (rk.routed_out_va - rk.scratch_arena.buf.va) + @as(u64, cp.pid) * h_us * 2;
                const src_off = (@as(usize, cp.ri) * MAX_P + @as(usize, cp.pid)) * h_us;
                try self.device.copyH2D(rk.scratch_arena.buf, dst_off, std.mem.sliceAsBytes(st.out_f16[src_off..][0..h_us]));
            }
            st.total_h2d_ns += @intCast(@max(@as(i128, 0), util.common.nowNs() - t_h2d0));
        }
        st.total_cpu_pairs += cpu_pair_count;
        st.total_layers += 1;
        st.total_total_ns += @intCast(@max(@as(i128, 0), util.common.nowNs() - t_layer0));
    }

    /// Sorts cold-miss expert IDs ascending by prompt-end heat (deterministic
    /// `eid asc` tie-break) so the coldest misses stream first and the hottest
    /// prompt-end experts land in the final wave, remaining VRAM-resident at
    /// decode start. 100% lossless: only reorders wave execution.
    pub fn sortColdMissesHeatAsc(eids: []u32, heat: []const u64) void {
        if (eids.len <= 1) return;
        std.mem.sort(u32, eids, heat, struct {
            fn lessThan(h: []const u64, a: u32, b: u32) bool {
                const ha = if (a < h.len) h[a] else 0;
                const hb = if (b < h.len) h[b] else 0;
                if (ha != hb) return ha < hb;
                return a < b;
            }
        }.lessThan);
    }

    fn runRankMoEOffloadWaves(
        self: *Runner,
        rk: *RankState,
        li: usize,
        m_tokens: u32,
        tk: u32,
        h: u32,
        clamp_lim: f32,
        ne: u32,
        pairs: u32,
    ) !void {
        const lay = &rk.w.layers[li];
        const plan = rk.w.tp_plan;
        const is_ep = plan.moe_is_ep;
        const ep_w = plan.moe_ep_world;
        const ep_r = plan.moe_ep_rank;

        var cold_heat: [512]u64 = @splat(0);
        var raw_cnt: usize = 0;
        for (0..pairs) |pi| {
            const raw_id = self.host_rids[pi];
            if (raw_id < 0) {
                rk.host_wave_wts[pi] = 0.0;
                continue;
            }
            const geid: u32 = @as(u32, @intCast(raw_id)) % ne;
            if (is_ep and ((geid % ep_w) != ep_r)) {
                rk.host_wave_wts[pi] = 0.0;
                continue;
            }
            rk.host_wave_wts[pi] = self.host_wts[pi];
            const le: u32 = if (is_ep) (geid / ep_w) else geid;
            if (le < cold_heat.len and tk > 0) {
                const tok_idx: u64 = @as(u64, pi / tk);
                cold_heat[le] +|= tok_idx + 1;
            }
            rk.host_wave_rids[raw_cnt] = le;
            raw_cnt += 1;
        }
        if (is_ep) {
            try self.device.copyH2D(rk.scratch_arena.buf, rk.eweights_s.offset, std.mem.sliceAsBytes(rk.host_wave_wts[0..pairs]));
        }

        const uniq_n = dedupU32Into(rk.host_wave_rids[0..raw_cnt], rk.host_uniq_eids);
        const pager_opt = rk.w.expert_pager;
        const slot_budget: usize = if (pager_opt) |ep| ep.layerVramSlots(li) else plan.n_experts_local;
        const dyn_budget: usize = if (pager_opt) |ep| ep.layerDynamicSlots(li) else slot_budget;
        if (pager_opt) |ep| {
            var res_end: usize = 0;
            for (0..uniq_n) |ui| {
                const eid_loc = rk.host_uniq_eids[ui];
                if (ep.expertVramSlot(li, eid_loc) != null) {
                    const tmp = rk.host_uniq_eids[res_end];
                    rk.host_uniq_eids[res_end] = eid_loc;
                    rk.host_uniq_eids[ui] = tmp;
                    res_end += 1;
                }
            }
            if (m_tokens > 1 and res_end < uniq_n) {
                sortColdMissesHeatAsc(rk.host_uniq_eids[res_end..uniq_n], &cold_heat);
            }
        }

        var w_start: usize = 0;
        while (w_start < uniq_n) {
            if (w_start > 0 and lay.experts == .hi2v6) {
                try self.quantizeAct(rk, rk.norm_out_va, m_tokens, h, rk.x_i8_va, rk.x_sc_va);
            }
            var w_end: usize = w_start;
            if (pager_opt) |ep| {
                var dyn_used: usize = 0;
                while (w_end < uniq_n and (w_end - w_start) < slot_budget) {
                    const eid_loc = rk.host_uniq_eids[w_end];
                    const uses_dyn = !ep.isExpertPinned(li, eid_loc);
                    if (uses_dyn) {
                        if (dyn_used >= dyn_budget) break;
                        dyn_used += 1;
                    }
                    w_end += 1;
                }
                if (w_end == w_start) w_end = @min(uniq_n, w_start + 1);
            } else {
                w_end = @min(uniq_n, w_start + slot_budget);
            }
            const wave_slice = rk.host_uniq_eids[w_start..w_end];
            if (pager_opt) |ep| {
                try ep.prepareLayerExperts(li, wave_slice);
            }
            for (0..pairs) |pi| {
                const raw_id = self.host_rids[pi];
                if (raw_id < 0) {
                    rk.host_wave_rids[pi] = abi.HIX2_MOE_SKIP_EID;
                    continue;
                }
                const geid: u32 = @as(u32, @intCast(raw_id)) % ne;
                if (is_ep and ((geid % ep_w) != ep_r)) {
                    rk.host_wave_rids[pi] = abi.HIX2_MOE_SKIP_EID;
                    continue;
                }
                const le: u32 = if (is_ep) (geid / ep_w) else geid;
                if (std.mem.indexOfScalar(u32, wave_slice, le) != null) {
                    rk.host_wave_rids[pi] = switch (lay.experts) {
                        .hi2v6, .trellismx => le,
                        .mxfp => if (pager_opt) |ep| ep.expertVramSlot(li, le).? else le,
                        .fitq2 => return error.InvalidFitq2ExpertDispatch,
                    };
                } else {
                    rk.host_wave_rids[pi] = abi.HIX2_MOE_SKIP_EID;
                }
            }
            try self.device.copyH2D(rk.scratch_arena.buf, rk.eids_s.offset, std.mem.sliceAsBytes(rk.host_wave_rids[0..pairs]));
            const n_exp_arg: u32 = switch (lay.experts) {
                .hi2v6 => |eb| eb.n_experts_local,
                .trellismx => |eb| eb.n_experts_local,
                .mxfp => |eb| eb.n_vram_slots,
                .fitq2 => return error.InvalidFitq2ExpertDispatch,
            };
            try self.submitRdnaRoutedMoeDispatch(rk, lay, m_tokens, tk, plan.moe_inter_local, h, clamp_lim, rk.eids_va, n_exp_arg, pairs, false, null);
            if (w_end < uniq_n) try self.syncRank(rk);
            w_start = w_end;
        }
    }

    fn runRankMoEOffloadWorker(
        self: *Runner,
        rk: *RankState,
        li: usize,
        m_tokens: u32,
        tk: u32,
        h: u32,
        clamp_lim: f32,
        ne: u32,
        pairs: u32,
        err_out: *?anyerror,
    ) void {
        self.runRankMoEOffloadWaves(rk, li, m_tokens, tk, h, clamp_lim, ne, pairs) catch |e| {
            err_out.* = e;
        };
    }

    fn getDeltaVa(rk: *RankState) u64 {
        return rk.delta_va;
    }

    fn allReduceF16(self: *Runner, comptime getVa: fn (*RankState) u64, n_elems: usize) !void {
        const w = self.ranks.len;
        if (w <= 1) return;
        var vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        for (0..w) |ri| vas[ri] = getVa(&self.ranks[ri]);
        const tp = if (self.fitq2_host_reduce)
            if (self.fitq2_decode_tp_group) |*alternate| alternate else &self.tp_group.?
        else
            &self.tp_group.?;
        try tp.allReduceF16Async(vas[0..w], vas[0..w], n_elems, self.tp_queues[0..w]);
    }

    fn tryAllReduceMhcCombineF16(
        self: *Runner,
        gates_vas: []const u64,
        m_tokens: u32,
        hidden: u32,
        res_f32: u32,
    ) !bool {
        const w = self.ranks.len;
        if (w <= 1 or self.is_metal or self.tp_group == null) return false;
        const tp = if (self.fitq2_host_reduce and self.tp_group.?.ar_oneshot_mhc[0] != null)
            if (self.fitq2_decode_tp_group) |*alternate| alternate else &self.tp_group.?
        else
            &self.tp_group.?;
        const hier = tp.hier_mode != .off and tp.ar_hier_mhc_f16[0] != null;
        const flat = tp.ar_oneshot_mhc[0] != null and self.ranks[0].w.quant_mode == .fitq2;
        if (!hier and !flat) return false;
        var in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var res_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        for (0..w) |ri| {
            in_vas[ri] = self.ranks[ri].delta_va;
            res_vas[ri] = self.ranks[ri].res_va;
        }
        if (flat and try tp.tryOneShotMhc(in_vas[0..w], res_vas[0..w], gates_vas[0..w], m_tokens, hidden, res_f32 != 0, self.tp_queues[0..w])) return true;
        if (!hier) return false;
        tp.allReduceMhcCombineF16Async(
            in_vas[0..w],
            null,
            res_vas[0..w],
            gates_vas[0..w],
            m_tokens,
            hidden,
            res_f32 != 0,
            self.tp_queues[0..w],
        ) catch |err| switch (err) {
            error.InvalidChunkSize, error.UnsupportedTopology => return false,
            else => return err,
        };
        return true;
    }

    fn quantizeAct(self: *const Runner, rk: *const RankState, src_va: u64, n_rows: u32, k_cols: u32, dst_i8_va: u64, dst_sc_va: u64) !void {
        return self.quantizeActStrided(rk, src_va, n_rows, k_cols, 0, dst_i8_va, dst_sc_va);
    }

    fn quantizeActStrided(self: *const Runner, rk: *const RankState, src_va: u64, n_rows: u32, k_cols: u32, x_stride: u32, dst_i8_va: u64, dst_sc_va: u64) !void {
        return self.quantizeActPadded(rk, src_va, n_rows, k_cols, x_stride, 0, dst_i8_va, dst_sc_va);
    }

    fn quantizeActPadded(self: *const Runner, rk: *const RankState, src_va: u64, n_rows: u32, k_cols: u32, x_stride: u32, dst_stride: u32, dst_i8_va: u64, dst_sc_va: u64) !void {
        if (self.is_metal and rk.w.quant_mode == .trellismx) return;
        if (rk.w.quant_mode == .trellismx) {
            try self.sub(rk, rk.k.trellis_quant_i8_row.?, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41QuantI8RowArgs{
                .x_va = src_va,
                .out_i8_va = dst_i8_va,
                .out_sc_va = dst_sc_va,
                .n_rows = n_rows,
                .k_cols = k_cols,
                .x_stride = x_stride,
                .pad0 = dst_stride,
            });
            return;
        }
        std.debug.assert(x_stride == 0 and dst_stride == 0);
        if (rk.w.quant_mode != .hi2_v6) return;
        const qa = abi.Hix2FwhtQuantI8Args{
            .x_va = src_va,
            .inv_col_scale_va = 0,
            .experts_desc_va = 0,
            .router_ids_va = 0,
            .out_i8_va = dst_i8_va,
            .out_sc_va = dst_sc_va,
            .n_rows = n_rows,
            .x_src_div = 1,
            .expert_mod = 1,
            .k_cols = k_cols,
            .rot_in = rk.w.mc.hi2_rot_in,
            .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = 0,
            .seed = rk.w.mc.hi2_col_seed,
        };
        if (self.is_metal) {
            try self.sub(rk, rk.k.metal.?.fwht_quant_i8, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, qa);
            return;
        }
        const tiles = k_cols >> 7;
        if (n_rows > 1 and tiles > 0 and tiles <= 4 and rk.k.v5_fwht_quant_multirow != null) {
            const rows_per_cta = 8 / tiles;
            const grid_x = (n_rows + rows_per_cta - 1) / rows_per_cta;
            try self.sub(rk, rk.k.v5_fwht_quant_multirow.?, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, qa);
        } else {
            try self.sub(rk, rk.k.v5_fwht_quant.?, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, qa);
        }
    }

    fn quantizeActWithOff(self: *const Runner, rk: *const RankState, src_va: u64, n_rows: u32, k_cols: u32, col_off: u32, dst_i8_va: u64, dst_sc_va: u64) !void {
        if (rk.w.quant_mode == .trellismx) {
            return self.quantizeAct(rk, src_va, n_rows, k_cols, dst_i8_va, dst_sc_va);
        }
        if (rk.w.quant_mode != .hi2_v6) return;
        if (col_off == 0) {
            return self.quantizeAct(rk, src_va, n_rows, k_cols, dst_i8_va, dst_sc_va);
        }
        const qa = abi.Hix2FwhtQuantI8Args{
            .x_va = src_va,
            .inv_col_scale_va = 0,
            .experts_desc_va = 0,
            .router_ids_va = 0,
            .out_i8_va = dst_i8_va,
            .out_sc_va = dst_sc_va,
            .n_rows = n_rows,
            .x_src_div = 1,
            .expert_mod = 1,
            .k_cols = k_cols,
            .rot_in = rk.w.mc.hi2_rot_in,
            .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = col_off,
            .seed = rk.w.mc.hi2_col_seed,
        };
        if (self.is_metal) {
            try self.sub(rk, rk.k.metal.?.fwht_quant_i8, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, qa);
        } else {
            try self.sub(rk, rk.k.v5_fwht_quant.?, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, qa);
        }
    }

    /// FITQ2 projection through the shared `fitq2_projection.Projection.submit` path
    /// (preserves dynamic LDS for aligned `rot_in > 1024` rotations and selected prefill tile).
    fn configureFitq2Proj(self: *const Runner, rk: *const RankState, fm: fitq2_projection.Projection) fitq2_projection.Projection {
        var proj = fm;
        proj.prefill = self.fitq2_prefill;
        proj.prefill_tile = self.fitq2_prefill_tile;
        const is_tp4_rdna2 = (self.ranks.len == 4 and rk.w.quant_mode == .fitq2 and self.device.gfxTarget(rk.dev_idx) == hal.parseGfxTarget("gfx1030"));
        proj.multi_row_gemv = is_tp4_rdna2;
        proj.greedy_order = self.fitq2_ordered_verify;
        if (is_tp4_rdna2) proj.row_select_world = 4;
        if (rk.dense_fitq2) |st| {
            proj.twopass_va = st.twopass_va;
            proj.twopass_bytes = st.twopass_bytes;
        }
        return proj;
    }

    const SHARED_TWOPASS_SLOT_BYTES: u64 = 4 * 1024 * 1024;

    fn sharedFitq2TwopassFits(proj: fitq2_projection.Projection, twopass_bytes: u64) bool {
        if (twopass_bytes < 3 * SHARED_TWOPASS_SLOT_BYTES) return false;
        if (proj.desc.r_total == 0 or proj.desc.k_cols == 0) return false;
        if ((proj.desc.r_total & 15) != 0 or (proj.desc.k_cols & 15) != 0) return false;
        if (proj.desc.eff_scale_va == 0 or proj.desc.code < abi.HIX2_FITQ_CODE_FQ0P5) return false;
        if (fitq2_twopass.shiftCForCode(proj.desc.code) == null) return false;
        const w_bytes = fitq2_twopass.alignUp256(@as(u64, proj.desc.r_total) * @as(u64, proj.desc.k_cols));
        return w_bytes <= SHARED_TWOPASS_SLOT_BYTES;
    }

    fn submitSharedFitq2Fused(
        self: *const Runner,
        rk: *const RankState,
        sw1: fitq2_projection.Projection,
        sw3: fitq2_projection.Projection,
        sw2: fitq2_projection.Projection,
        h: u32,
        sh_inter_loc: u32,
        m_tokens: u32,
        clamp_limit: f32,
        predecoded: bool,
    ) !void {
        const st = &rk.dense_fitq2.?;
        const can_share_q = (sw1.desc.k_cols == sw3.desc.k_cols and
            sw1.desc.rot_in == sw3.desc.rot_in and
            sw1.desc.sign_in_va == sw3.desc.sign_in_va);
        const gu_stride: u32 = 2 * sh_inter_loc;
        const disjoint_tp = (m_tokens >= fitq2_twopass.DEFAULT_MIN_M and st.kernels.has_twopass and
            sharedFitq2TwopassFits(sw1, st.twopass_bytes) and
            sharedFitq2TwopassFits(sw3, st.twopass_bytes) and
            sharedFitq2TwopassFits(sw2, st.twopass_bytes));
        var p1 = self.configureFitq2Proj(rk, sw1);
        var p3 = self.configureFitq2Proj(rk, sw3);
        var p2 = self.configureFitq2Proj(rk, sw2);
        if (disjoint_tp) {
            p1.twopass_va = st.twopass_va;
            p1.twopass_bytes = SHARED_TWOPASS_SLOT_BYTES;
            p1.twopass_skip_decode = predecoded;
            p3.twopass_va = st.twopass_va + SHARED_TWOPASS_SLOT_BYTES;
            p3.twopass_bytes = SHARED_TWOPASS_SLOT_BYTES;
            p3.twopass_skip_decode = predecoded;
            p2.twopass_va = st.twopass_va + 2 * SHARED_TWOPASS_SLOT_BYTES;
            p2.twopass_bytes = SHARED_TWOPASS_SLOT_BYTES;
            p2.twopass_skip_decode = predecoded;
        }
        // Only overlap sw3 with sw1 when twopass buffers are disjoint (or twopass is inactive).
        const sw3_can_overlap = can_share_q and (disjoint_tp or m_tokens < fitq2_twopass.DEFAULT_MIN_M or !st.kernels.has_twopass or st.twopass_va == 0);
        try p1.submitWithOpts(self.device, rk.q, &st.kernels, st.scratch, rk.norm_out_va, h, rk.gate_buf_va, gu_stride, m_tokens, .{ .flush_doorbell = false }, .{ .skip_unrot = true });
        try p3.submitWithOpts(self.device, rk.q, &st.kernels, st.scratch, rk.norm_out_va, h, rk.gate_buf_va + @as(u64, sh_inter_loc) * 2, gu_stride, m_tokens, .{ .flush_doorbell = false }, .{ .skip_quant = can_share_q, .skip_unrot = true, .barrier = !sw3_can_overlap });
        const sw_args: abi.Hix2FitqClampedSwigluQuantA8Args = .{
            .swiglu = .{
                .gate_up_va = rk.gate_buf_va,
                .w13_descs_va = sw1.desc_va,
                .w2_descs_va = sw2.desc_va,
                .sorted_ids_va = 0,
                .out_i8_va = st.scratch.activation.va,
                .out_sc_va = st.scratch.scales.va,
                .out_sum_va = st.scratch.sums.va,
                .n_pairs = m_tokens,
                .k_cols = sh_inter_loc,
                .expert_mod = 1,
                .gate_up_stride = gu_stride,
            },
            .limit = clamp_limit,
            ._pad = 0,
        };
        try self.sub(rk, st.kernels.clamped_swiglu_quant_a8_blk128.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, sw_args);
        try p2.submitWithOpts(self.device, rk.q, &st.kernels, st.scratch, rk.gate_buf_va, sh_inter_loc, rk.shared_out_va, sw2.desc.r_total, m_tokens, .{ .flush_doorbell = false }, .{ .skip_quant = true });
    }

    fn predecodeSharedFitq2ForLayer(self: *const Runner, rk: *const RankState, li: usize) !bool {
        const st = if (rk.dense_fitq2) |*s| s else return false;
        if (self.is_metal or !st.kernels.has_twopass or st.twopass_bytes < 3 * SHARED_TWOPASS_SLOT_BYTES) return false;
        const lay = &rk.w.layers[li];
        if (!rk.w.tp_plan.shared_active) return false;
        const m1 = lay.shared_w1 orelse return false;
        const m3 = lay.shared_w3 orelse return false;
        const m2 = lay.shared_w2 orelse return false;
        if (m1 != .fitq2 or m3 != .fitq2 or m2 != .fitq2) return false;
        const sw1 = m1.fitq2;
        const sw3 = m3.fitq2;
        const sw2 = m2.fitq2;
        if (!sharedFitq2TwopassFits(sw1, st.twopass_bytes) or
            !sharedFitq2TwopassFits(sw3, st.twopass_bytes) or
            !sharedFitq2TwopassFits(sw2, st.twopass_bytes)) return false;
        const dec1 = st.kernels.forCodeDecodeToI8(sw1.desc.code) orelse return false;
        const dec3 = st.kernels.forCodeDecodeToI8(sw3.desc.code) orelse return false;
        const dec2 = st.kernels.forCodeDecodeToI8(sw2.desc.code) orelse return false;
        const items = [_]struct { proj: fitq2_projection.Projection, kern: hal.KernelDesc, off: u64 }{
            .{ .proj = sw1, .kern = dec1, .off = 0 },
            .{ .proj = sw3, .kern = dec3, .off = SHARED_TWOPASS_SLOT_BYTES },
            .{ .proj = sw2, .kern = dec2, .off = 2 * SHARED_TWOPASS_SLOT_BYTES },
        };
        for (items, 0..) |it, idx| {
            const n_kt = it.proj.desc.k_cols / 16;
            const da = abi.Hix2Fitq2DecodeToI8Args{
                .desc_va = it.proj.desc_va,
                .out_i8_va = st.twopass_va + it.off,
                .r0 = 0,
                .ns = it.proj.desc.r_total,
                .n_kt = n_kt,
                ._pad = 0,
            };
            try self.device.submitKernelEx(
                rk.q,
                it.kern,
                .{ fitq2_twopass.decodeGridX(it.proj.desc.r_total, n_kt), 1, 1 },
                .{ 256, 1, 1 },
                0,
                std.mem.asBytes(&da),
                null,
                .{ .flush_doorbell = false, .barrier = (idx == 0) },
            );
        }
        return true;
    }

    fn submitFitq2DenseOpts(
        self: *const Runner,
        rk: *const RankState,
        fm: fitq2_projection.Projection,
        kernels: *const fitq_loader_common.Fitq2Kernels,
        scratch: fitq2_projection.Scratch,
        x_va: u64,
        x_stride: u32,
        out_va: u64,
        out_stride: u32,
        tokens: u32,
        sopts: fitq2_projection.SubmitOpts,
    ) !void {
        const proj = self.configureFitq2Proj(rk, fm);
        return proj.submitWithOpts(self.device, rk.q, kernels, scratch, x_va, x_stride, out_va, out_stride, tokens, .{ .flush_doorbell = false }, sopts);
    }

    fn submitFitq2DenseSkipUnrot(
        self: *const Runner,
        rk: *const RankState,
        fm: fitq2_projection.Projection,
        kernels: *const fitq_loader_common.Fitq2Kernels,
        scratch: fitq2_projection.Scratch,
        x_va: u64,
        x_stride: u32,
        out_va: u64,
        out_stride: u32,
        tokens: u32,
    ) !void {
        if (util.env.fitq2_preset.active == .off) {
            return self.submitFitq2DenseOpts(rk, fm, kernels, scratch, x_va, x_stride, out_va, out_stride, tokens, .{ .skip_unrot = true });
        }
        try self.submitFitq2Phase(rk, fm, kernels, scratch, x_va, x_stride, out_va, out_stride, tokens, false, .quantize, true);
        try self.submitFitq2Phase(rk, fm, kernels, scratch, x_va, x_stride, out_va, out_stride, tokens, true, .multiply, true);
    }

    fn canFuseWoAToB(
        self: *const Runner,
        rk: *const RankState,
        wo_a_groups: []const weights_mod.Ds41Mat,
        wo_b_mat: weights_mod.Ds41Mat,
        o_rank: u32,
        m_tokens: u32,
    ) bool {
        if (self.is_metal or m_tokens == 0 or o_rank == 0 or (o_rank & 127) != 0) return false;
        const st = if (rk.dense_fitq2) |*s| s else return false;
        if (wo_b_mat != .fitq2) return false;
        const wo_b = wo_b_mat.fitq2;
        const o_tot_u64 = @as(u64, wo_a_groups.len) * o_rank;
        if (o_tot_u64 == 0 or o_tot_u64 > std.math.maxInt(u32)) return false;
        const o_tot: u32 = @intCast(o_tot_u64);
        if (o_tot == 0 or (o_tot & 127) != 0 or wo_b.desc.k_cols != o_tot) return false;
        const blocks = @as(usize, m_tokens) * (o_tot / 128);
        if (st.scratch.activation.size < @as(usize, m_tokens) * o_tot or
            st.scratch.scales.size < blocks * @sizeOf(f32) or
            st.scratch.sums.size < blocks * @sizeOf(i32)) return false;
        for (wo_a_groups) |mg| {
            if (mg != .fitq2) return false;
            if (mg.fitq2.desc.r_total != o_rank) return false;
            if (st.kernels.selectUnrotQuantA8Blk128(m_tokens, o_rank, mg.fitq2.desc.rot_out, wo_b.desc.rot_in) == null) return false;
        }
        return true;
    }

    fn submitUnrotQuantWoAToB(
        self: *const Runner,
        rk: *const RankState,
        wo_a_groups: []const weights_mod.Ds41Mat,
        wo_b: fitq2_projection.Projection,
        o_rank: u32,
        m_tokens: u32,
    ) !void {
        const st = &rk.dense_fitq2.?;
        const o_tot: u32 = @intCast(wo_a_groups.len * o_rank);
        const grp_k_blk: u32 = o_rank / 128;
        const grp_sign_words: u32 = o_rank / 32;
        for (wo_a_groups, 0..) |mg, g| {
            const fm = mg.fitq2;
            const ql = st.kernels.selectUnrotQuantA8Blk128(m_tokens, o_rank, fm.desc.rot_out, wo_b.desc.rot_in).?;
            const uq_args = abi.Hix2FitqUnrotQuantA8Blk128Args{
                .y_va = rk.grouped_va + @as(u64, g) * o_rank * 2,
                .out_signs_va = fm.desc.out_signs_va,
                .sign_in_va = if (wo_b.desc.sign_in_va != 0) wo_b.desc.sign_in_va + @as(u64, g) * grp_sign_words * @sizeOf(u32) else 0,
                .out_i8_va = st.scratch.activation.va + @as(u64, g) * o_rank,
                .out_sc_va = st.scratch.scales.va + @as(u64, g) * grp_k_blk * @sizeOf(f32),
                .out_sum_va = st.scratch.sums.va + @as(u64, g) * grp_k_blk * @sizeOf(i32),
                .n_rows = m_tokens,
                .k_cols = o_rank,
                .rot_out = fm.desc.rot_out,
                .rot_in = wo_b.desc.rot_in,
                .y_stride = o_tot,
                .write_unrot = 0,
                .out_k_stride = o_tot,
                ._pad = 0,
            };
            try self.device.submitKernelEx(rk.q, ql.kd, ql.grid, ql.block, ql.lds, std.mem.asBytes(&uq_args), null, .{ .flush_doorbell = false, .barrier = (g == 0) });
        }
    }

    fn submitFitq2Dense(
        self: *const Runner,
        rk: *const RankState,
        fm: fitq2_projection.Projection,
        kernels: *const fitq_loader_common.Fitq2Kernels,
        scratch: fitq2_projection.Scratch,
        x_va: u64,
        x_stride: u32,
        out_va: u64,
        out_stride: u32,
        tokens: u32,
    ) !void {
        if (util.env.fitq2_preset.active == .off) {
            return self.submitFitq2DenseOpts(rk, fm, kernels, scratch, x_va, x_stride, out_va, out_stride, tokens, .{});
        }
        return self.submitFitq2Phase(rk, fm, kernels, scratch, x_va, x_stride, out_va, out_stride, tokens, false, .full, true);
    }

    // Isolated KFD fixture. Only device zero is active. Exercise both the
    // shared-input and different-sign cases with the serving dispatch code.
    pub fn checkProjectionPair(allocator: std.mem.Allocator, device: hal.DeviceHAL, q: hal.QueueHandle, sig: *hal.Signal, arena: *arena_mod.VramArena, kernels: *const fitq_loader_common.Fitq2Kernels, f: fitq2_projection.Projection, x: u64, tokens: u32) !u32 {
        if (tokens < 4 or tokens > 24 or f.desc.rot_in <= 1 or f.desc.rot_out <= 1) return 0;
        const k = f.desc.k_cols;
        const n = f.desc.r_total;
        if (fitq2_projection.verifyTile(kernels.forCode(f.desc.code), tokens, k, n, true) == null) return 0;
        var ranks: [4]RankState = undefined;
        const rk = &ranks[0];
        rk.dev_idx = 0;
        rk.q = q;
        // The scale and sum planes hold only four bytes per 128 columns.
        // One extra row can be too small for the aligned start of plane B.
        const row_bytes = k / 128 * 4;
        const padding_rows = (127 + row_bytes - 1) / row_bytes;
        const scratch = try fitq2_projection.Scratch.alloc(arena, 2 * tokens + padding_rows, k);
        if (fitq2_projection.pairScratch(scratch, tokens, k) == null) return error.PairFixtureTooSmall;
        rk.dense_fitq2 = .{ .kernels = kernels.*, .scratch = scratch };
        var rn: Runner = undefined;
        rn.device = device;
        rn.ranks = &ranks;
        rn.is_metal = false;
        rn.fitq2_pair_issue = true;
        rn.fitq2_tile_verify = true;
        rn.fitq2_plain8 = true;
        rn.fitq2_joint16 = tokens > 8;
        rn.fitq2_grid24 = tokens > 8;
        rn.fitq2_row_select = false;
        rn.fitq2_dense_verify = false;
        rn.fitq2_byte_cache = false;
        rn.fitq2_reuse8 = false;
        const bytes = @as(usize, tokens) * n * 2;
        const y = try arena.alloc(bytes * 2, 256);
        const ref = try allocator.alloc(u8, bytes * 2);
        defer allocator.free(ref);
        const got = try allocator.alloc(u8, bytes * 2);
        defer allocator.free(got);
        const signs = try allocator.alloc(u8, k / 8);
        defer allocator.free(signs);
        @memset(signs, 0x5a);
        const alt = try arena.allocUpload(device, signs, 128);
        for ([_]bool{ false, true }) |shared| {
            var g = f;
            if (!shared) g.desc.sign_in_va = alt.va;
            try rn.submitFitq2Dense(rk, f, kernels, scratch, x, k, y.va, n, tokens, false);
            try rn.submitFitq2Dense(rk, g, kernels, scratch, x, k, y.va + bytes, n, tokens, false);
            try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
            try device.waitSignal(q, sig, 10_000_000_000);
            try arena.copyOut(device, ref, y);
            if (!shared and std.mem.eql(u8, ref[0..bytes], ref[bytes..])) return error.PairReferenceDidNotChange;
            for (0..3) |_| {
                @memset(got, 0xff);
                try arena.copyIn(device, y, got);
                if (!try rn.tryPairIssue(rk, .{ .fitq2 = f }, .{ .fitq2 = g }, x, y.va, y.va + bytes, tokens)) return error.PairDispatchUnavailable;
                try device.submitBarrierEx(q, &.{}, sig, .{ .release = .system });
                try device.waitSignal(q, sig, 10_000_000_000);
                try arena.copyOut(device, got, y);
                if (!std.mem.eql(u8, ref, got)) {
                    std.debug.print("[pair-mismatch] k={d} n={d} tokens={d} shared={} left={} right={}\n", .{ k, n, tokens, shared, std.mem.eql(u8, ref[0..bytes], got[0..bytes]), std.mem.eql(u8, ref[bytes..], got[bytes..]) });
                    return error.VerificationFailed;
                }
            }
        }
        return 6;
    }

    const DensePhase = enum { full, quantize, multiply, rotate };

    // Bound each unordered run to the second of two independent dispatches.
    // The first packet in each phase orders the previous pair. All consumers
    // use the normal barrier, including when the second rotation is absent.
    fn tryPairIssue(self: *const Runner, rk: *const RankState, left: weights_mod.Ds41Mat, right: weights_mod.Ds41Mat, x: u64, out_a: u64, out_b: u64, tokens: u32) !bool {
        if (!self.fitq2_pair_issue or self.ranks.len != 4 or self.is_metal or
            tokens < 4 or tokens > 24 or left != .fitq2 or right != .fitq2 or
            self.fitq2_byte_cache or self.fitq2_row_select or self.fitq2_reuse8 or
            self.device.gfxTarget(rk.dev_idx) != hal.parseGfxTarget("gfx1030")) return false;
        // Keep wider pairs on the one-grid path only. The ordinary
        // multi-tile loop issues several packets per projection.
        if (tokens > 8 and (!self.fitq2_joint16 or !self.fitq2_grid24)) return false;
        const st = if (rk.dense_fitq2) |*state| state else return false;
        const a = left.fitq2;
        const b = right.fitq2;
        const k = a.desc.k_cols;
        if (k != b.desc.k_cols or a.desc.rot_out <= 1 or b.desc.rot_out <= 1) return false;
        const sa = st.scratch;
        const sb = fitq2_projection.pairScratch(sa, tokens, k) orelse return false;
        const bytes_a = @as(u64, tokens) * a.desc.r_total * 2;
        const bytes_b = @as(u64, tokens) * b.desc.r_total * 2;
        if (out_a < out_b + bytes_b and out_b < out_a + bytes_a) return false;
        for ([_]fitq2_projection.Projection{ a, b }) |f| {
            const tile = if (f.desc.code == abi.HIX2_FITQ_CODE_V2_PLAIN8) self.fitq2_plain8 else self.fitq2_tile_verify;
            const matmul = st.kernels.forCode(f.desc.code);
            if (fitq2_projection.verifyTile(matmul, tokens, k, f.desc.r_total, tile) == null) return false;
            if (tokens > 8 and matmul.verify_grid24 == null) return false;
        }
        const shared = a.desc.rot_in == b.desc.rot_in and a.desc.sign_in_va == b.desc.sign_in_va;
        for ([_]DensePhase{ .quantize, .multiply, .rotate }) |phase| {
            try self.submitFitq2Phase(rk, a, &st.kernels, sa, x, k, out_a, a.desc.r_total, tokens, false, phase, true);
            try self.submitFitq2Phase(rk, b, &st.kernels, if (shared) sa else sb, x, k, out_b, b.desc.r_total, tokens, shared, phase, false);
        }
        return true;
    }

    fn submitFitq2Phase(
        self: *const Runner,
        rk: *const RankState,
        fm: fitq2_projection.Projection,
        kernels: *const fitq_loader_common.Fitq2Kernels,
        scratch: fitq2_projection.Scratch,
        x_va: u64,
        x_stride: u32,
        out_va: u64,
        out_stride: u32,
        tokens: u32,
        reuse_quantized_input: bool,
        phase: DensePhase,
        ordered: bool,
    ) !void {
        if (tokens == 0) return;
        if (!kernels.loaded) return error.MissingFitq2Kernels;
        const k = fm.desc.k_cols;
        const n = fm.desc.r_total;
        if (k == 0 or n == 0 or x_stride < k or out_stride < n) return error.InvalidFitq2ProjectionShape;
        if (fm.desc.rot_in > 1024) return error.UnsupportedFitq2Rotation; // would need 16 KiB LDS
        const blocks = @as(usize, tokens) * ((@as(usize, k) + 127) / 128);
        if (scratch.activation.size < @as(usize, tokens) * k or
            scratch.scales.size < blocks * @sizeOf(f32) or scratch.sums.size < blocks * @sizeOf(i32))
        {
            return error.InsufficientFitq2ProjectionScratch;
        }
        if ((phase == .full or phase == .quantize) and !reuse_quantized_input) {
            const qargs = abi.Hix2FitqQuantA8Blk128Args{
                .x_va = x_va,
                .sign_in_va = fm.desc.sign_in_va,
                .out_i8_va = scratch.activation.va,
                .out_sc_va = scratch.scales.va,
                .out_sum_va = scratch.sums.va,
                .n_rows = tokens,
                .k_cols = k,
                .rot_in = fm.desc.rot_in,
                .x_stride = x_stride,
                .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
                ._pad = 0,
            };
            const ql = kernels.selectQuantA8Blk128(tokens, k, fm.desc.rot_in);
            try self.device.submitKernelEx(rk.q, ql.kd, ql.grid, ql.block, ql.lds, std.mem.asBytes(&qargs), null, .{ .barrier = ordered });
        }
        if (phase == .quantize) return;
        if (phase != .rotate) {
            const matmul = kernels.forCode(fm.desc.code);
            const tile_enabled = if (fm.desc.code == abi.HIX2_FITQ_CODE_V2_PLAIN8)
                self.fitq2_plain8 and self.ranks.len == 4
            else
                self.fitq2_tile_verify;
            const tile = fitq2_projection.verifyTile(matmul, tokens, k, n, tile_enabled and (tokens == 4 or self.ranks.len == 4) and (tokens <= 8 or self.fitq2_joint16));
            const multi = fitq2_projection.multiRowGemv(matmul, tokens, self.fitq2_dense_verify);
            const dispatch = if (self.fitq2_row_select and tile != null)
                fitq2_projection.RowDispatch.select(true, self.ranks.len, !self.is_metal and self.device.gfxTarget(rk.dev_idx) == hal.parseGfxTarget("gfx1030"), self.fitq2_byte_cache, fm.desc.code, tokens, k, n)
            else
                fitq2_projection.RowDispatch.unchanged;
            if (!dispatch.useWide(matmul) and (tokens <= 4 or multi != null or tile != null)) {
                const byte_va = if (tokens >= 4 and tile != null and self.ranks.len == 4 and self.fitq2_byte_cache) rk.fitq2_bytes.get(fm.desc_va) else null;
                const args = abi.Hix2FitqGemvA8Args{
                    .x_i8_va = scratch.activation.va,
                    .x_sc_va = scratch.scales.va,
                    .x_sum_va = scratch.sums.va,
                    .desc_va = byte_va orelse fm.desc_va,
                    .router_ids_va = 0,
                    .out_va = out_va,
                    .m_tokens = tokens,
                    .out_stride = out_stride,
                    .expert_mod = 1,
                    .x_src_div = 1,
                    .out_f32 = 0,
                    .use_slc = 0,
                };
                if (tile) |op| {
                    const reuse = fitq2_projection.reuseEnabled(self.fitq2_reuse8 or dispatch == .reuse8, self.ranks.len, byte_va != null);
                    const grid = fitq2_projection.useGrid24(self.fitq2_grid24, self.ranks.len, tokens, byte_va != null, reuse);
                    try fitq2_projection.submitTiles(self.device, rk.q, if (byte_va != null) matmul.verify_bytes.? else op, args, n, k, byte_va != null, if (reuse) matmul.verify_reuse8 else null, fm.desc.code == abi.HIX2_FITQ_CODE_V2_PLAIN8, if (grid) matmul.verify_grid24 else null, .{ .barrier = ordered });
                } else try self.sub(rk, multi orelse matmul.gemv_a8, .{ (n + 63) / 64, if (multi != null) 1 else tokens, 1 }, .{ 64, 1, 1 }, args);
            } else {
                const cfg = if (dispatch.useWide(matmul)) fitq2_projection.RowDispatch.launchWide(matmul, n) else self.fitq2_prefill_tile.launch(matmul, tokens, k, n);
                try self.sub(rk, cfg.kernel, cfg.grid, cfg.block, abi.Hix2FitqGemmA8Args{
                    .x_i8_va = scratch.activation.va,
                    .x_sc_va = scratch.scales.va,
                    .x_sum_va = scratch.sums.va,
                    .sorted_ids_va = 0,
                    .cta_info_va = 0,
                    .num_ctas_va = 0,
                    .descs_va = fm.desc_va,
                    .out_va = out_va,
                    .pairs = tokens,
                    .x_src_div = 1,
                    .out_stride = out_stride,
                    .expert_mod = 1,
                    .out_f32 = 0,
                    .split_k = 0,
                });
            }
        }
        if (phase == .multiply) return;
        if (fm.desc.rot_out > 1) {
            const rargs = abi.Hix2FitqUnrotOutArgs{
                .y_va = out_va,
                .out_signs_va = fm.desc.out_signs_va,
                .descs_va = 0,
                .eids_va = 0,
                .n_rows = tokens,
                .n_cols = n,
                .rot_out = fm.desc.rot_out,
                .out_stride = out_stride,
                .expert_mod = 0,
                .is_f32 = 0,
            };
            try self.device.submitKernelEx(rk.q, kernels.unrot_out, .{ (n + 511) / 512, tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rargs), null, .{ .barrier = ordered });
        }
    }

    fn submitMat(
        self: *const Runner,
        rk: *const RankState,
        mat: weights_mod.Ds41Mat,
        x_f16_va: u64,
        x_i8_va: u64,
        x_sc_va: u64,
        m_tokens: u32,
        out_va: u64,
    ) !void {
        return self.submitMatStrided(rk, mat, x_f16_va, x_i8_va, x_sc_va, m_tokens, out_va, 0);
    }

    fn submitMatStrided(
        self: *const Runner,
        rk: *const RankState,
        mat: weights_mod.Ds41Mat,
        x_f16_va: u64,
        x_i8_va: u64,
        x_sc_va: u64,
        m_tokens: u32,
        out_va: u64,
        out_stride_in: u32,
    ) !void {
        switch (mat) {
            .fitq2 => |fm| {
                const st = if (rk.dense_fitq2) |*state| state else return error.MissingFitq2Kernels;
                // Callers hand over contiguous F16 activations [m_tokens, k_cols].
                const out_ld: u32 = if (out_stride_in > 0) out_stride_in else fm.desc.r_total;
                return self.submitFitq2Dense(rk, fm, &st.kernels, st.scratch, x_f16_va, fm.desc.k_cols, out_va, out_ld, m_tokens);
            },
            .hi2v6 => |hm| {
                const r = hm.desc.r_total;
                const k_cols = hm.desc.k_cols;
                if (self.is_metal) {
                    const mk = rk.k.metal.?;
                    const use_dsv41_fast = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) == 0;
                    if (m_tokens < self.rcfg.prefill_nax_min_m) {
                        if (m_tokens > 1 and m_tokens <= 8) {
                            const is_soa = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                            const has_blk = (hm.desc.blk_scale_va != 0) and (hm.desc.blk_k > 0);
                            const use_p8_r4_m8 = use_dsv41_fast and is_soa and !has_blk and hm.desc.uniform_cid == 23 and (k_cols & 15) == 0 and self.m1_kernel_override != 1 and (mk.v6_gemv_a8_dsv41_p8_r4_m8 != null);
                            if (use_p8_r4_m8) {
                                try self.sub(rk, mk.v6_gemv_a8_dsv41_p8_r4_m8.?, .{ (r + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2V5GemvA8Args{
                                    .x_i8_va = x_i8_va,
                                    .x_sc_va = x_sc_va,
                                    .desc_va = hm.desc_va,
                                    .router_ids_va = 0,
                                    .out_va = out_va,
                                    .m_tokens = m_tokens,
                                    .out_stride = r,
                                    .expert_mod = 1,
                                    .x_src_div = 1,
                                    .out_f32 = 0,
                                    .use_slc = 0,
                                });
                                return;
                            }
                            const use_soa_h4_m8 = use_dsv41_fast and self.m1_kernel_override != 1 and (mk.v6_gemv_a8_dsv41_soa_h4_m8 != null);
                            const k_m8 = if (use_soa_h4_m8) mk.v6_gemv_a8_dsv41_soa_h4_m8.? else if (use_dsv41_fast) mk.v6_gemv_a8_dsv41_sk16_m8 else mk.v6_gemv_a8_sk16_m8;
                            const blk_m8: [3]u32 = if (use_soa_h4_m8) .{ 256, 1, 1 } else .{ 512, 1, 1 };
                            try self.sub(rk, k_m8, .{ (r + 15) / 16, 1, 1 }, blk_m8, abi.Hix2V5GemvA8Args{
                                .x_i8_va = x_i8_va,
                                .x_sc_va = x_sc_va,
                                .desc_va = hm.desc_va,
                                .router_ids_va = 0,
                                .out_va = out_va,
                                .m_tokens = m_tokens,
                                .out_stride = r,
                                .expert_mod = 1,
                                .x_src_div = 1,
                                .out_f32 = 0,
                                .use_slc = 0,
                            });
                            return;
                        }
                        const m1_sel = self.selectM1KernelForDesc(rk, hm.desc, use_dsv41_fast);
                        try self.sub(rk, m1_sel.kd, .{ (r + m1_sel.row_div - 1) / m1_sel.row_div, m_tokens, 1 }, m1_sel.blk, abi.Hix2V5GemvA8Args{
                            .x_i8_va = x_i8_va,
                            .x_sc_va = x_sc_va,
                            .desc_va = hm.desc_va,
                            .router_ids_va = 0,
                            .out_va = out_va,
                            .m_tokens = m_tokens,
                            .out_stride = r,
                            .expert_mod = 1,
                            .x_src_div = 1,
                            .out_f32 = 0,
                            .use_slc = 0,
                        });
                        return;
                    }
                    const n_kt = k_cols / 16;
                    const is_soa = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                    const apply_rs = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_APPLY_RS) != 0;
                    const use_dec_u4 = is_soa and use_dsv41_fast and (k_cols & 15) == 0;

                    var r0: u32 = 0;
                    while (r0 < r) {
                        const ns = @min(self.rcfg.nax_row_chunk, r - r0);
                        const dec_grid: [3]u32 = if (use_dec_u4 and (ns & 15) == 0 and (r0 & 15) == 0)
                            .{ ns / 16, ((n_kt + 15) / 16), 1 }
                        else
                            .{ ((ns / 16) * n_kt + 7) / 8, 1, 1 };
                        const dec_blk: [3]u32 = if (use_dec_u4 and (ns & 15) == 0 and (r0 & 15) == 0)
                            .{ 128, 1, 1 }
                        else
                            .{ 256, 1, 1 };
                        const actual_dec_k = if (use_dec_u4 and (ns & 15) == 0 and (r0 & 15) == 0)
                            mk.v6_decode_i8_soa_u4
                        else if (is_soa)
                            mk.v6_decode_i8_soa
                        else
                            mk.v6_decode_i8_nosoa;
                        try self.sub(rk, actual_dec_k, dec_grid, dec_blk, abi.Hix2V6DecodeToI8Args{
                            .desc_va = hm.desc_va,
                            .out_i8_va = rk.w_i8_pf_va,
                            .r0 = r0,
                            .ns = ns,
                            .n_kt = n_kt,
                            ._pad = 0,
                        });
                        const n_blk: u32 = if (hm.desc.blk_k > 0) k_cols / hm.desc.blk_k else 0;
                        const bs_va: u64 = if (hm.desc.blk_scale_va != 0)
                            hm.desc.blk_scale_va + @as(u64, r0) * n_blk * 2
                        else
                            0;
                        const rs_va: u64 = if (apply_rs) hm.desc.row_scale_va + @as(u64, r0) * 4 else 0;
                        try self.sub(rk, mk.v6_pf_nax_64x64, .{ (ns + 63) / 64, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, abi.Hix2V6PfDot4Args{
                            .x_q_va = x_i8_va,
                            .x_sc_va = x_sc_va,
                            .w_i8_va = rk.w_i8_pf_va,
                            .blk_scale_va = bs_va,
                            .row_scale_va = rs_va,
                            .out_va = out_va + @as(u64, r0) * 2,
                            .M = m_tokens,
                            .ns = ns,
                            .K = k_cols,
                            .out_stride = r,
                            .blk_k = hm.desc.blk_k,
                            .n_blk = n_blk,
                            .flags = if (apply_rs) abi.HIX2_V6_PF_FLAG_APPLY_RS else 0,
                            .split_k = 1,
                        });
                        r0 += ns;
                    }
                    return;
                }

                // RDNA HI2 v6 dispatch
                const out_ld: u32 = if (out_stride_in > 0) out_stride_in else r;
                const n_rt: u32 = (r + 15) / 16;
                const v6_soa = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                const no_cb3 = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) == 0;
                if (m_tokens <= 8) {
                    const bpw_x16: u32 = arch_spec.hi2V6BpwX16(hm.desc.n_words);
                    const slc_bit: u32 = hi2_cache_hint.hi2V6CacheHintBitsWithMode(
                        rk.arch_spec_v,
                        m_tokens,
                        arch_spec.useSlcForMatrixInModel(rk.arch_spec_v, m_tokens, 16, r, k_cols, bpw_x16, false, rk.w.total_vram_bytes),
                        self.dlc_bypass_mode,
                    );
                    const dv = abi.Hix2V5GemvA8Args{
                        .x_i8_va = x_i8_va,
                        .x_sc_va = x_sc_va,
                        .desc_va = hm.desc_va,
                        .router_ids_va = 0,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .out_stride = out_ld,
                        .expert_mod = 1,
                        .x_src_div = 1,
                        .out_f32 = 0,
                        .use_slc = arch_spec.v5GemvUseSlcFlags((slc_bit & 1) != 0, false, util.env.isKirPrefetchEnabled()) |
                            (slc_bit & hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL),
                    };
                    const fast_k: ?hal.KernelDesc = if (v6_soa and no_cb3) switch (hm.desc.uniform_cid) {
                        18 => if (m_tokens <= 4) rk.k.v6_gemv_a8_cid18_soa_m4 else rk.k.v6_gemv_a8_cid18_soa_m8,
                        2 => if (m_tokens <= 4) rk.k.v6_gemv_a8_cid2_soa_m4 else rk.k.v6_gemv_a8_cid2_soa_m8,
                        5 => if (m_tokens <= 4) rk.k.v6_gemv_a8_cid5_soa_m4 else rk.k.v6_gemv_a8_cid5_soa_m8,
                        6 => if (m_tokens <= 4) rk.k.v6_gemv_a8_cid6_soa_m4 else rk.k.v6_gemv_a8_cid6_soa_m8,
                        23 => if (m_tokens <= 4) rk.k.v6_gemv_a8_plain8_soa_m4 else rk.k.v6_gemv_a8_plain8_soa_m8,
                        else => null,
                    } else null;
                    if (fast_k) |fk| {
                        try self.sub(rk, fk, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, dv);
                    } else if (m_tokens >= 2) {
                        const m_blk: u32 = if (v6_soa) 128 else 256;
                        const kern = if (m_tokens <= 4) rk.k.v6_gemv_a8_m4.? else if (m_tokens <= 6) rk.k.v6_gemv_a8_m6.? else rk.k.v6_gemv_a8_m8.?;
                        try self.sub(rk, kern, .{ n_rt, 1, 1 }, .{ m_blk, 1, 1 }, dv);
                    } else if (k_cols >= 512 and r <= 16384) {
                        try self.sub(rk, rk.k.v6_gemv_a8_cta_sk4.?, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, dv);
                    } else {
                        try self.sub(rk, rk.k.v6_gemv_a8.?, .{ n_rt, 1, 1 }, .{ 64, 1, 1 }, dv);
                    }
                    return;
                }

                const mm = abi.Hix2V5GemmA8Args{
                    .x_i8_va = x_i8_va,
                    .x_sc_va = x_sc_va,
                    .sorted_ids_va = 0,
                    .cta_info_va = 0,
                    .num_ctas_va = 0,
                    .descs_va = hm.desc_va,
                    .out_va = out_va,
                    .pairs = m_tokens,
                    .x_src_div = 1,
                    .out_stride = out_ld,
                    .expert_mod = 0,
                    .out_f32 = arch_spec.v5GemmOutF32Flags(false, util.env.isKirPrefetchEnabled()),
                    .split_k = 0,
                };
                const use_bm64 = m_tokens >= 32;
                const apply_rs = (hm.desc.flags & abi.HIX2_HI2V6_FLAG_APPLY_RS) != 0;
                const is_plain8_bm64 = use_bm64 and v6_soa and no_cb3 and (hm.desc.uniform_cid == 23) and hm.desc.blk_k == 0 and r >= 128 and (r & 127) == 0;
                const is_plain8_bm32 = (rk.is_rdna2 or m_tokens >= 17) and v6_soa and no_cb3 and (hm.desc.uniform_cid == 23) and hm.desc.blk_k == 0 and r >= 128 and (r & 127) == 0;
                const pf_bm = arch_spec.selectPfDot4Bm(rk.arch_spec_v, m_tokens, r, rk.live_cus);
                const use_two_pass_bm32 = (pf_bm == 32) and
                    (if (hm.desc.blk_k >= 64) rk.k.v6_pf_dot4_32x128x64_blk != null else rk.k.v6_pf_dot4_32x128x64 != null);
                const eff_pf_bm: u32 = if (use_two_pass_bm32) 32 else 64;
                const two_pass_k: ?hal.KernelDesc = if (use_bm64 and !is_plain8_bm64 and rk.w_i8_pf_va != 0 and (r & 15) == 0 and (k_cols & 63) == 0 and (hm.desc.blk_k == 0 or hm.desc.blk_k >= 64))
                    (if (use_two_pass_bm32)
                        (if (hm.desc.blk_k >= 64) rk.k.v6_pf_dot4_32x128x64_blk else rk.k.v6_pf_dot4_32x128x64)
                    else
                        (if (hm.desc.blk_k >= 64) rk.k.v6_pf_dot4_64x128x64_blk else rk.k.v6_pf_dot4_64x128x64))
                else
                    null;
                const dec_pass_k: ?hal.KernelDesc = if (v6_soa) (if (no_cb3) rk.k.v6_decode_i8_soa_coop else null) else rk.k.v6_decode_i8_nosoa;
                const use_w4a4_now = self.w4a4_prefill and
                    m_tokens >= 64 and
                    (two_pass_k != null and dec_pass_k != null) and
                    (rk.w4a4_aq_va != 0 and rk.w4a4_wq_va != 0) and
                    (rk.k.w4a4_pack_act != null and rk.k.w4a4_pack_w_i8 != null and rk.k.w4a4_gemm_64x128 != null);
                if (is_plain8_bm64) {
                    // Use proven BK=128 bm64_bn128_plain8 (1.70 ms @ m=2048, 0.124 ms @ m=47 vs 4.73 ms / 0.166 ms for 64x128x64_plain8).
                    try self.sub(rk, rk.k.v6_gemm_a8_bm64_bn128_plain8.?, .{ (r + 127) / 128, (m_tokens + 63) / 64, 1 }, .{ 256, 1, 1 }, mm);
                } else if (!use_w4a4_now and
                    ((canUseDirectDenseSoaFastBm64(hm.desc, m_tokens, r, k_cols, rk.live_cus) and rk.k.v6_pf_dot4_64x128x64_soa_fast != null) or
                        (canUseDirectDenseSoaFast(hm.desc, m_tokens, r, k_cols) and rk.k.v6_pf_dot4_32x128x64_soa != null)))
                {
                    // Direct-decode uniform non-plain8 Hi2 V6 SoA ({1,2,5,6,17,33}) in dense mode (cta_info_va==0),
                    // eliminating two-pass v6_decode_i8_soa_coop -> w_i8_pf_va -> v6_pf_dot4_64x128x64 HBM round-trips.
                    // Prefer BM=64 (2x fewer weight decodes/loads + L3 reuse) when the grid saturates live CUs.
                    if (canUseDirectDenseSoaFastBm64(hm.desc, m_tokens, r, k_cols, rk.live_cus) and
                        rk.k.v6_pf_dot4_64x128x64_soa_fast != null)
                    {
                        try self.sub(rk, rk.k.v6_pf_dot4_64x128x64_soa_fast.?, .{ (r + 127) / 128, (m_tokens + 63) / 64, 1 }, .{ 256, 1, 1 }, abi.Hix2V6GemmA8DualArgs{
                            .base = mm,
                            .descs3_va = 0,
                            .out3_va = 0,
                        });
                    } else {
                        try self.submitRdnaMoe32x128Soa(
                            rk,
                            mm,
                            (r + 127) / 128,
                            (m_tokens + 31) / 32,
                            weights_mod.hi2DescCidMaskBit(hm.desc),
                            false,
                            false,
                        );
                    }
                } else if (two_pass_k != null and dec_pass_k != null) {
                    const max_chunk_rows: u32 = @min(@max(self.rcfg.nax_row_chunk, 2048), 2048);
                    const n_kt = k_cols / 16;
                    const n_blk: u32 = if (hm.desc.blk_k > 0) k_cols / hm.desc.blk_k else 0;
                    if (use_w4a4_now) {
                        try self.sub(rk, rk.k.w4a4_pack_act.?, .{ m_tokens, (k_cols + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2W4a4PackActArgs{
                            .x_i8_va = x_i8_va,
                            .x_sc_va = x_sc_va,
                            .aq_va = rk.w4a4_aq_va,
                            .sa_va = rk.w4a4_sa_va,
                            .zp_va = rk.w4a4_zp_va,
                            .m_tokens = m_tokens,
                            .k_cols = k_cols,
                        });
                    }
                    var r0: u32 = 0;
                    while (r0 < r) {
                        const ns = @min(max_chunk_rows, r - r0);
                        const n_tiles = ((ns + 15) / 16) * n_kt;
                        try self.sub(rk, dec_pass_k.?, .{ (n_tiles + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2V6DecodeToI8Args{
                            .desc_va = hm.desc_va,
                            .out_i8_va = rk.w_i8_pf_va,
                            .r0 = r0,
                            .ns = ns,
                            .n_kt = n_kt,
                            ._pad = 0,
                        });
                        const bs_va: u64 = if (hm.desc.blk_scale_va != 0)
                            hm.desc.blk_scale_va + @as(u64, r0) * n_blk * 2
                        else
                            0;
                        const rs_va: u64 = if (apply_rs) hm.desc.row_scale_va + @as(u64, r0) * 4 else 0;
                        if (use_w4a4_now) {
                            try self.sub(rk, rk.k.w4a4_pack_w_i8.?, .{ ns, (k_cols + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2W4a4PackWArgs{
                                .w_i8_va = rk.w_i8_pf_va,
                                .blk_scale_va = bs_va,
                                .wq_va = rk.w4a4_wq_va,
                                .ws_va = rk.w4a4_ws_va,
                                .sumq_va = rk.w4a4_sumq_va,
                                .ns = ns,
                                .k_cols = k_cols,
                                .blk_k = hm.desc.blk_k,
                                .n_blk = n_blk,
                            });
                            try self.sub(rk, rk.k.w4a4_gemm_64x128.?, .{ (ns + 127) / 128, (m_tokens + 63) / 64, 1 }, .{ 256, 1, 1 }, abi.Hix2W4a4GemmArgs{
                                .aq_va = rk.w4a4_aq_va,
                                .sa_va = rk.w4a4_sa_va,
                                .zp_va = rk.w4a4_zp_va,
                                .wq_va = rk.w4a4_wq_va,
                                .ws_va = rk.w4a4_ws_va,
                                .sumq_va = rk.w4a4_sumq_va,
                                .row_scale_va = rs_va,
                                .out_va = out_va + @as(u64, r0) * 2,
                                .M = m_tokens,
                                .ns = ns,
                                .K = k_cols,
                                .out_stride = out_ld,
                                .flags = if (apply_rs) abi.HIX2_W4A4_FLAG_APPLY_RS else 0,
                                .pad0 = 0,
                            });
                        } else {
                            const pf_grid_x = ((m_tokens + eff_pf_bm - 1) / eff_pf_bm) * ((ns + 127) / 128);
                            try self.sub(rk, two_pass_k.?, .{ pf_grid_x, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2V6PfDot4Args{
                                .x_q_va = x_i8_va,
                                .x_sc_va = x_sc_va,
                                .w_i8_va = rk.w_i8_pf_va,
                                .blk_scale_va = bs_va,
                                .row_scale_va = rs_va,
                                .out_va = out_va + @as(u64, r0) * 2,
                                .M = m_tokens,
                                .ns = ns,
                                .K = k_cols,
                                .out_stride = out_ld,
                                .blk_k = hm.desc.blk_k,
                                .n_blk = n_blk,
                                .flags = if (apply_rs) abi.HIX2_V6_PF_FLAG_APPLY_RS else 0,
                                .split_k = 1,
                            });
                        }
                        r0 += ns;
                    }
                } else if (is_plain8_bm32) {
                    try self.sub(rk, rk.k.v6_gemm_a8_bm32_bn128_plain8.?, .{ (r + 127) / 128, (m_tokens + 31) / 32, 1 }, .{ 128, 1, 1 }, mm);
                } else if (use_bm64) {
                    try self.sub(rk, rk.k.v6_gemm_a8_bm64.?, .{ (m_tokens + 63) / 64, n_rt, 1 }, .{ 128, 1, 1 }, mm);
                } else {
                    const bm16_blk: u32 = if (rk.is_rdna3) 128 else 64;
                    try self.sub(rk, rk.k.v6_gemm_a8_bm16.?, .{ (m_tokens + 15) / 16, n_rt, 1 }, .{ bm16_blk, 1, 1 }, mm);
                }
            },
            .i8_blk => |im| {
                const slc_bit: u32 = if (arch_spec.useSlcForMatrixInModel(rk.arch_spec_v, m_tokens, 1, im.rows, im.cols, 132, m_tokens > 1, rk.w.total_vram_bytes)) 1 else 0;
                const out_stride: u32 = if (out_stride_in > 0) out_stride_in else im.rows;
                if (m_tokens <= 8) {
                    try self.sub(rk, rk.k.trellis_i8_blk64_gemv.?, .{ (im.rows + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41I8BlkGemvArgs{
                        .x_i8_va = x_i8_va,
                        .x_sc_va = x_sc_va,
                        .w_i8_va = im.w_i8_va,
                        .blk_sc_va = im.blk_sc_va,
                        .out_va = out_va,
                        .m_tokens = m_tokens,
                        .n_rows = im.rows,
                        .k_cols = im.cols,
                        .out_stride = out_stride,
                        .use_slc = slc_bit,
                        .pad0 = 0,
                    });
                    return;
                }
                const pf_bm = arch_spec.selectPfDot4Bm(rk.arch_spec_v, m_tokens, im.rows, rk.live_cus);
                const use_bm32 = (pf_bm == 32) and (rk.k.v6_pf_dot4_32x128x64_blk != null);
                const pf_k = if (use_bm32) rk.k.v6_pf_dot4_32x128x64_blk.? else rk.k.v6_pf_dot4_64x128x64_blk.?;
                const eff_bm: u32 = if (use_bm32) 32 else 64;
                const pf_grid_x = ((m_tokens + eff_bm - 1) / eff_bm) * ((im.rows + 127) / 128);
                try self.sub(rk, pf_k, .{ pf_grid_x, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2V6PfDot4Args{
                    .x_q_va = x_i8_va,
                    .x_sc_va = x_sc_va,
                    .w_i8_va = im.w_i8_va,
                    .blk_scale_va = im.blk_sc_va,
                    .row_scale_va = 0,
                    .out_va = out_va,
                    .M = m_tokens,
                    .ns = im.rows,
                    .K = im.cols,
                    .out_stride = out_stride,
                    .blk_k = im.blk_k,
                    .n_blk = im.cols / im.blk_k,
                    .flags = 0,
                    .split_k = 1,
                });
            },
            .mxfp4 => |mm| {
                if (self.is_metal) {
                    try mtp_mod.launchMxfpMatmul(self.device, rk.q, &rk.mk_opt.?, mm.toMtpMat(true), true, x_f16_va, m_tokens, out_va);
                    return;
                }
                const slc_bit: u32 = if (arch_spec.useSlcForMatrixInModel(rk.arch_spec_v, m_tokens, 1, mm.rows, mm.cols, 68, m_tokens > 1, rk.w.total_vram_bytes)) 1 else 0;
                const args = abi.Hix2Mxfp4GemmArgs{
                    .a_va = x_f16_va,
                    .a_scale_va = 0,
                    .b_q_va = mm.b_q_va,
                    .b_scale_va = mm.b_sc_va,
                    .c_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = mm.rows,
                    .k_cols = mm.cols,
                    .ldc = if (out_stride_in > 0) out_stride_in else mm.rows,
                    .out_f32 = 0,
                    .use_slc = slc_bit,
                    .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
                };
                if (m_tokens <= 8) {
                    try self.sub(rk, rk.k.mxfp4_gemv_f16.?, .{ (mm.rows + 1) / 2, (m_tokens + 3) / 4, 1 }, .{ 64, 1, 1 }, args);
                } else if ((mm.cols % 32 == 0) and rk.k.mxfp4_gemm_64x128_f16 != null) {
                    try self.sub(rk, rk.k.mxfp4_gemm_64x128_f16.?, .{ (mm.rows + 127) / 128, (m_tokens + 63) / 64, 1 }, .{ 256, 1, 1 }, args);
                } else {
                    try self.sub(rk, rk.k.mxfp4_gemm_f16.?, .{ (mm.rows + 63) / 64, (m_tokens + 31) / 32, 1 }, .{ 128, 1, 1 }, args);
                }
            },
            .mxfp8 => |mm| {
                if (self.is_metal) {
                    try mtp_mod.launchMxfpMatmul(self.device, rk.q, &rk.mk_opt.?, mm.toMtpMat(false), false, x_f16_va, m_tokens, out_va);
                    return;
                }
                const slc_bit: u32 = if (arch_spec.useSlcForMatrixInModel(rk.arch_spec_v, m_tokens, 1, mm.rows, mm.cols, 132, m_tokens > 1, rk.w.total_vram_bytes)) 1 else 0;
                const args = abi.Hix2Mxfp8GemmArgs{
                    .a_va = x_f16_va,
                    .a_scale_va = 0,
                    .b_q_va = mm.b_q_va,
                    .b_scale_va = mm.b_sc_va,
                    .c_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = mm.rows,
                    .k_cols = mm.cols,
                    .ldc = if (out_stride_in > 0) out_stride_in else mm.rows,
                    .group_size = mm.group_size,
                    .scale_mode = mm.scale_mode,
                    .a_scale_k_groups = 0,
                    .out_f32 = 0,
                    .use_slc = slc_bit,
                    .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
                };
                if (m_tokens <= 8) {
                    try self.sub(rk, rk.k.mxfp8_w8a16_gemv.?, .{ (mm.rows + 1) / 2, (m_tokens + 3) / 4, 1 }, .{ 64, 1, 1 }, args);
                } else if ((mm.cols % 32 == 0) and (mm.group_size >= 16 and mm.group_size % 16 == 0) and rk.k.mxfp8_w8a16_gemm_64x128 != null) {
                    try self.sub(rk, rk.k.mxfp8_w8a16_gemm_64x128.?, .{ (mm.rows + 127) / 128, (m_tokens + 63) / 64, 1 }, .{ 256, 1, 1 }, args);
                } else {
                    try self.sub(rk, rk.k.mxfp8_w8a16_gemm.?, .{ (mm.rows + 63) / 64, (m_tokens + 31) / 32, 1 }, .{ 128, 1, 1 }, args);
                }
            },
            .f16_or_bf16 => |fm| {
                if (!self.is_metal and m_tokens > 8 and !fm.is_bf16 and fm.fp16_range_safe and
                    (fm.cols & 7) == 0 and ((x_f16_va | fm.va | out_va) & 15) == 0)
                {
                    if (rk.k.dense_gemm) |dg| {
                        const seg = [_]abi.Hix2DenseGemmSeg{.{
                            .x_va = x_f16_va,
                            .w_va = fm.va,
                            .out_va = out_va,
                            .g_begin = 0,
                            .g_end = 0,
                            .n_rows = fm.rows,
                            .ldx = fm.cols,
                            .ldo = if (out_stride_in > 0) out_stride_in else fm.rows,
                            .out_f32 = 0,
                        }};
                        _ = try dense_gemm_mod.submitExWithSplitK(
                            self.device,
                            rk.q,
                            rk.dev_idx,
                            dg,
                            m_tokens,
                            fm.cols,
                            &seg,
                            false,
                            null,
                            null,
                            .{ .flush_doorbell = false },
                        );
                        return;
                    }
                }
                if ((!self.is_metal and m_tokens > 8 and fm.rows >= 64) or (self.is_metal and m_tokens >= self.rcfg.prefill_nax_min_m and fm.fp16_range_safe)) {
                    if (rk.k.dense_bf16_gemm) |gemm_k| {
                        try self.sub(rk, gemm_k, .{ (fm.rows + 63) / 64, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Bf16GemvArgs{
                            .x_va = x_f16_va,
                            .w_va = fm.va,
                            .out_va = out_va,
                            .m_tokens = m_tokens,
                            .n_rows = fm.rows,
                            .k_cols = fm.cols,
                            .w_is_bf16 = @intFromBool(fm.is_bf16),
                            .out_f32 = 0,
                            .pad0 = 0,
                        });
                        return;
                    }
                }
                const batched = (m_tokens > 1 and m_tokens <= 8);
                try self.sub(rk, rk.k.dense_bf16_gemv, .{ (fm.rows + 3) / 4, if (batched) 1 else m_tokens, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Bf16GemvArgs{
                    .x_va = x_f16_va,
                    .w_va = fm.va,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = fm.rows,
                    .k_cols = fm.cols,
                    .w_is_bf16 = @intFromBool(fm.is_bf16),
                    .out_f32 = 0,
                    .pad0 = if (batched) 1 else 0,
                });
            },
        }
    }

    fn resolveOffloadedMoEMap(self: *Runner, rk: *RankState, pool_layer_idx: u32, pairs: u32) !void {
        const pool = rk.w.moe_pool orelse return error.MissingExpertPool;
        try self.device.submitBarrier(rk.q, &.{}, rk.sig_ptr);
        try self.device.waitSignal(rk.q, rk.sig_ptr, 60_000_000_000);
        const n_pairs: usize = pairs;
        const ne_usize: usize = rk.w.mc.n_routed_experts;
        const raw_slice = self.eids_host[0..n_pairs];
        const map_slice = self.eids_host[n_pairs .. n_pairs + ne_usize];
        if (rk.scratch_arena.buf.host_ptr) |hp| {
            const dev_eids: [*]align(4) const i32 = @ptrCast(@alignCast(hp + rk.eids_offset));
            @memcpy(raw_slice, dev_eids[0..n_pairs]);
            try pool.prepareBatchSlotMap(pool_layer_idx, raw_slice, map_slice);
            const dev_map: [*]align(4) i32 = @ptrCast(@alignCast(hp + rk.moe_slot_map_s.offset));
            @memcpy(dev_map[0..ne_usize], map_slice);
        } else {
            const eids_s = arena_mod.VramSlice{ .va = rk.eids_va, .offset = rk.eids_offset, .size = n_pairs * 4 };
            try rk.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(raw_slice), eids_s);
            try pool.prepareBatchSlotMap(pool_layer_idx, raw_slice, map_slice);
            const map_s = arena_mod.VramSlice{ .va = rk.moe_slot_map_s.va, .offset = rk.moe_slot_map_s.offset, .size = ne_usize * 4 };
            try rk.scratch_arena.copyIn(self.device, map_s, std.mem.sliceAsBytes(map_slice));
        }
    }

    fn recordPatch(cap: ?*std.ArrayList(DecodePatch), g_opt: *const ?aql_graph.AqlGraph, patch: DecodePatch) !void {
        if (cap) |list| {
            const g = g_opt.*.?;
            var p = patch;
            p.ka_off = g.last_ka_off;
            p.op_idx = if (g.packets.items.len > 0)
                @intCast(g.packets.items.len - 1)
            else
                @intCast(g.fallback_ops.items.len - 1);
            try list.append(g.allocator, p);
        }
    }

    fn writeScalar(hp: [*]u8, ka_off: u32, comptime T: type, val: T) void {
        const bytes = std.mem.asBytes(&val);
        @memcpy(hp[ka_off..][0..@sizeOf(T)], bytes);
    }

    fn patchDecodeGraphRank(dg: *RankDecodeGraph, rk: *const RankState, rkv: *const RankKvState, start_pos: u32, mc: *const model_config.ModelConfig) void {
        const head_dim = mc.head_dim;
        const idx_dim = mc.indexer_head_dim;

        for (dg.patches.items) |p| {
            var g = &(dg.segs[p.seg_idx].?);
            const hp = g.kernarg_buf.host_ptr orelse continue;
            switch (p.kind) {
                .rope_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"), u32, start_pos),
                .kv_copy_dst => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = if (rkv.usesMainKvStage())
                        rk.comp_kv_stage_va
                    else
                        rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41CopyRowsArgs, "dst_va"), u64, dst_va);
                },
                .kv_comp_out => {
                    const row_start: u32 = (start_pos / p.ratio) + p.row_delta;
                    const dst_va = if (rkv.usesMainKvStage())
                        rk.comp_kv_stage_va + @as(u64, p.row_delta) * head_dim * 2
                    else
                        rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41CompressPoolArgs, "out_va"), u64, dst_va);
                },
                .kv_rmsnorm => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = if (p.owner & 0x80 != 0)
                        rkv.index_k_vas[p.owner & 0x7F] + @as(u64, row_start) * idx_dim * 2
                    else if (rkv.usesMainKvStage())
                        rk.comp_kv_stage_va
                    else
                        rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RmsNormArgs, "x_va"), u64, dst_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RmsNormArgs, "out_va"), u64, dst_va);
                },
                .kv_quant_x => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = if (rkv.usesMainKvStage())
                        rk.comp_kv_stage_va
                    else
                        rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2FwhtQuantI8Args, "x_va"), u64, dst_va);
                },
                .kv_quant_i8_row_x => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = if (rkv.usesMainKvStage())
                        rk.comp_kv_stage_va
                    else
                        rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41QuantI8RowArgs, "x_va"), u64, dst_va);
                },
                .kv_quant_i8_dst => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = rkv.main_kv_vas[p.owner] + @as(u64, row_start) * rkv.main_kv_row_bytes;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41KvQuantI8G32Args, "dst_i8_va"), u64, dst_va);
                },
                .kv_quant_rkv_dst => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = rkv.main_kv_vas[p.owner] + @as(u64, row_start) * rkv.main_kv_row_bytes;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41KvQuantRkvArgs, "dst_rkv_va"), u64, dst_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41KvQuantRkvArgs, "row_start"), u32, row_start);
                },
                .kv_idx_wk_out => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2V5GemvA8Args, "out_va"), u64, dst_va);
                },
                .kv_i8_blk_wk_out => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41I8BlkGemvArgs, "out_va"), u64, dst_va);
                },
                .kv_i8_blk_pf_wk_out => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2V6PfDot4Args, "out_va"), u64, dst_va);
                },
                .kv_dense_wk => {
                    const row_start: u32 = start_pos / p.ratio;
                    const src_va = if (rkv.usesMainKvStage())
                        rk.comp_kv_stage_va
                    else
                        rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    const dst_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41Bf16GemvArgs, "x_va"), u64, src_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41Bf16GemvArgs, "out_va"), u64, dst_va);
                },
                .kv_mxfp8_wk => {
                    const row_start: u32 = start_pos / p.ratio;
                    const src_va = if (rkv.usesMainKvStage())
                        rk.comp_kv_stage_va
                    else
                        rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    const dst_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Mxfp8GemmArgs, "a_va"), u64, src_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Mxfp8GemmArgs, "c_va"), u64, dst_va);
                },
                .kv_mxfp4_wk => {
                    const row_start: u32 = start_pos / p.ratio;
                    const src_va = if (rkv.usesMainKvStage())
                        rk.comp_kv_stage_va
                    else
                        rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    const dst_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Mxfp4GemmArgs, "a_va"), u64, src_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Mxfp4GemmArgs, "c_va"), u64, dst_va);
                },
                .kv_rope_idx => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "x_va"), u64, dst_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"), u32, row_start * p.ratio);
                },
                .kv_rope_main => {
                    const row_start: u32 = start_pos / p.ratio;
                    const dst_va = if (rkv.usesMainKvStage())
                        rk.comp_kv_stage_va
                    else
                        rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "x_va"), u64, dst_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41RopeArgs, "start_pos"), u32, row_start * p.ratio);
                },
                .idx_quant_k_i8 => {
                    const row_start: u32 = start_pos / p.ratio;
                    const src_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    const dst_i8_va = rkv.index_k_i8_vas[p.owner] + @as(u64, row_start) * idx_dim;
                    const dst_sc_va = rkv.index_k_sc_vas[p.owner] + @as(u64, row_start) * 4;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerQuantI8Args, "src_f16_va"), u64, src_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerQuantI8Args, "dst_i8_va"), u64, dst_i8_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerQuantI8Args, "dst_sc_va"), u64, dst_sc_va);
                },
                .kv_idx_quant_i8 => {
                    const row_start: u32 = start_pos / p.ratio;
                    const src_va = rkv.index_k_vas[p.owner] + @as(u64, row_start) * idx_dim * 2;
                    const dst_i8 = rkv.index_k_i8_vas[p.owner] + @as(u64, row_start) * idx_dim;
                    const dst_sc = rkv.index_k_sc_vas[p.owner] + @as(u64, row_start) * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41Int8QuantizeArgs, "src_f16_va"), u64, src_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41Int8QuantizeArgs, "dst_i8_va"), u64, dst_i8);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41Int8QuantizeArgs, "dst_sc_va"), u64, dst_sc);
                },
                .kv_main_quant_i8 => {
                    const row_start: u32 = start_pos / p.ratio;
                    const src_va = rkv.main_kv_vas[p.owner] + @as(u64, row_start) * head_dim * 2;
                    const dst_i8 = rkv.main_kv_i8_vas[p.owner] + @as(u64, row_start) * head_dim;
                    const dst_sc = rkv.main_kv_sc_vas[p.owner] + @as(u64, row_start) * (head_dim / 32) * 2;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41Int8QuantizeArgs, "src_f16_va"), u64, src_va);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41Int8QuantizeArgs, "dst_i8_va"), u64, dst_i8);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41Int8QuantizeArgs, "dst_sc_va"), u64, dst_sc);
                },
                .idx_score => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    if (g.packets.items.len > 0) {
                        const pkt = &g.packets.items[p.op_idx];
                        const wg_x = std.mem.readInt(u16, pkt[4..6], .little);
                        const grid_x = if (wg_x == 256) (max_c_rows + 7) / 8 else max_c_rows;
                        std.mem.writeInt(u32, pkt[12..16], grid_x * @as(u32, wg_x), .little);
                    } else {
                        const wg_x = g.fallback_ops.items[p.op_idx].kernel.block[0];
                        g.fallback_ops.items[p.op_idx].kernel.grid[0] = if (wg_x == 256) (max_c_rows + 7) / 8 else max_c_rows;
                    }
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "kv_len"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "max_kv_stride"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "start_pos"), u32, start_pos);
                },
                .idx_score_i8, .idx_score_i8_bn64 => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    const grid_x = if (p.kind == .idx_score_i8_bn64) (max_c_rows + 63) / 64 else (max_c_rows + 127) / 128;
                    if (g.packets.items.len > 0) {
                        const pkt = &g.packets.items[p.op_idx];
                        const wg_x = std.mem.readInt(u16, pkt[4..6], .little);
                        std.mem.writeInt(u32, pkt[12..16], grid_x * @as(u32, wg_x), .little);
                    } else {
                        g.fallback_ops.items[p.op_idx].kernel.grid[0] = grid_x;
                    }
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreI8Args, "kv_len"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreI8Args, "max_kv_stride"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreI8Args, "start_pos"), u32, start_pos);
                },
                .idx_score_i8_compact => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreI8CompactArgs, "kv_len"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreI8CompactArgs, "start_pos"), u32, start_pos);
                },
                .idx_score_nax => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    if (g.packets.items.len == 0) {
                        g.fallback_ops.items[p.op_idx].kernel.grid[0] = (max_c_rows + 31) / 32;
                    }
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "kv_len"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "max_kv_stride"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "start_pos"), u32, start_pos);
                },
                .idx_score_i8_crows => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreI8CrowsArgs, "kv_len"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerScoreI8CrowsArgs, "start_pos"), u32, start_pos);
                },
                .idx_topk => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkArgs, "score_stride"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkArgs, "start_pos"), u32, start_pos);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkArgs, "fixed_kv_len"), u32, max_c_rows);
                },
                .idx_topk_radix => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkRadixArgs, "score_stride"), u32, max_c_rows);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkRadixArgs, "start_pos"), u32, start_pos);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkRadixArgs, "fixed_kv_len"), u32, max_c_rows);
                },
                .idx_topk_multi => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    if (p.row_delta == 0) {
                        writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkMultiArgs, "score_stride"), u32, max_c_rows);
                    }
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkMultiArgs, "start_pos"), u32, start_pos);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkMultiArgs, "fixed_kv_len"), u32, max_c_rows);
                },
                .idx_topk_radix_compact => {
                    const max_c_rows: u32 = (start_pos + p.m_tokens) / p.ratio;
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkRadixArgs, "start_pos"), u32, start_pos);
                    writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41IndexerTopkRadixArgs, "fixed_kv_len"), u32, max_c_rows);
                },
                .sparse_mla_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41SparseMlaArgs, "start_pos"), u32, start_pos),
                .sparse_mla_mqa_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41SparseMlaMqaArgs, "start_pos"), u32, start_pos),
                .sparse_mla_mqa_ring_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41SparseMlaMqaRingArgs, "start_pos"), u32, start_pos),
                .sparse_mla_mqa_i8_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41SparseMlaMqaI8Args, "start_pos"), u32, start_pos),
                .sparse_mla_rkv_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41SparseMlaRkvArgs, "start_pos"), u32, start_pos),
                .win_store_pos => writeScalar(hp, p.ka_off + @offsetOf(abi.Hix2Ds41KvWindowStoreArgs, "start_pos"), u32, start_pos),
            }
        }
    }

    fn prepareRingResolveForReplay(self: *Runner, dg: *const DecodeParityGraph, kv: *KvState, start_pos: u32) !void {
        if (!kv.kv_ring_active) return;
        for (0..self.ranks.len) |ri| {
            var ks_mut = &(kv.ranks[ri].kv_stream orelse continue);
            for (dg.ranks[ri].ring_items.items) |it| {
                try ks_mut.writeResolveItemAt(it.item_idx, .{
                    .selected_va = it.selected_va,
                    .pos_start = start_pos,
                    .m_tokens = it.m_tokens,
                    .ratio = it.ratio,
                    .selected_k = it.selected_k,
                    .selected_stride = it.selected_k,
                    .use_sparse = if (it.selected_va != 0) 1 else 0,
                });
            }
        }
    }

    fn replaySegmentedGraphRank(self: *Runner, rk: *const RankState, dg: *const RankDecodeGraph, engram_async: ?*const AsyncEngramState) !void {
        var si: u8 = 0;
        while (si < dg.seg_count) : (si += 1) {
            if (engram_async) |ea_st| {
                var mask = dg.seg_slot_masks[si];
                while (mask != 0) {
                    const slot: usize = @ctz(mask);
                    try ea_st.waitSlot(slot);
                    mask &= mask - 1;
                }
            }
            const is_last = (si + 1 == dg.seg_count);
            if (self.rcfg.enforce_zero_eager_decode and !dg.segs[si].?.hasRecordedOps()) return error.EagerDecodeForbidden;
            try self.device.replayGraph(rk.q, &(dg.segs[si].?), if (is_last) rk.sig_ptr else null);
        }
        try self.device.waitSignal(rk.q, rk.sig_ptr, 60_000_000_000);
    }

    fn dedupU32Into(src: []const u32, dst: []u32) usize {
        var bits: [16]u64 = @splat(0);
        var n: usize = 0;
        for (src) |v| {
            if (n >= dst.len) break;
            if (v < 1024) {
                const w = v >> 6;
                const mask = @as(u64, 1) << @as(u6, @intCast(v & 63));
                if ((bits[w] & mask) != 0) continue;
                bits[w] |= mask;
            } else {
                if (std.mem.indexOfScalar(u32, dst[0..n], v) != null) continue;
            }
            dst[n] = v;
            n += 1;
        }
        return n;
    }

    fn submitRdnaMoe32x128Soa(
        self: *const Runner,
        rk: *const RankState,
        args_in: abi.Hix2V5GemmA8Args,
        gx: u32,
        max_ctas: u32,
        cid_mask: u64,
        has_cb3: bool,
        has_blk: bool,
    ) !void {
        const k_spec_mask: u64 = (@as(u64, 1) << 2) | (@as(u64, 1) << 5) | (@as(u64, 1) << 6) | (@as(u64, 1) << 17);
        const k_fast_mask: u64 = (@as(u64, 1) << 1) | k_spec_mask | (@as(u64, 1) << 33);
        const k_soa = rk.k.v6_pf_dot4_32x128x64_soa.?;
        if (!has_cb3 and !has_blk and cid_mask != 0) {
            const known = cid_mask & k_spec_mask;
            const other = cid_mask & ~k_spec_mask;
            // Single uniform CID in {2, 5, 6, 17}: use compile-time specialized 10w/simd kernel.
            if (other == 0 and @popCount(known) == 1 and
                rk.k.v6_pf_dot4_32x128x64_cid2 != null and
                rk.k.v6_pf_dot4_32x128x64_cid5 != null and
                rk.k.v6_pf_dot4_32x128x64_cid6 != null and
                rk.k.v6_pf_dot4_32x128x64_cid17 != null)
            {
                const kd = if ((known & (@as(u64, 1) << 5)) != 0)
                    rk.k.v6_pf_dot4_32x128x64_cid5.?
                else if ((known & (@as(u64, 1) << 6)) != 0)
                    rk.k.v6_pf_dot4_32x128x64_cid6.?
                else if ((known & (@as(u64, 1) << 2)) != 0)
                    rk.k.v6_pf_dot4_32x128x64_cid2.?
                else
                    rk.k.v6_pf_dot4_32x128x64_cid17.?;
                try self.sub(rk, kd, .{ gx, max_ctas, 1 }, .{ 256, 1, 1 }, args_in);
                return;
            }
            // Mixed/uniform DeepSeek-V4.1 shard CIDs in {1, 2, 5, 6, 17, 33}: single shared 10w/simd loop.
            if ((cid_mask & ~k_fast_mask) == 0) {
                if (rk.k.v6_pf_dot4_32x128x64_soa_fast) |k_fast| {
                    try self.sub(rk, k_fast, .{ gx, max_ctas, 1 }, .{ 256, 1, 1 }, args_in);
                    return;
                }
            }
        }
        try self.sub(rk, k_soa, .{ gx, max_ctas, 1 }, .{ 256, 1, 1 }, args_in);
    }

    fn filterExpertParallelRoutes(self: *const Runner, rk: *const RankState, pairs: u32, n_experts: u32, ep_rank: u32, ep_world: u32) !u64 {
        try self.sub(rk, rk.k.ds41_ep_filter_routes.?, .{ (pairs + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EpFilterArgs{
            .in_eids_va = rk.eids_va,
            .in_weights_va = rk.eweights_va,
            .out_eids_va = rk.wave_eids_va,
            .out_weights_va = rk.wave_eweights_va,
            .pairs = pairs,
            .n_experts = n_experts,
            .ep_rank = ep_rank,
            .ep_world = ep_world,
        });
        return rk.wave_eids_va;
    }

    fn submitRdnaRoutedMoeDispatch(
        self: *const Runner,
        rk: *const RankState,
        lay: *const weights_mod.LayerWeights,
        m_tokens: u32,
        tk: u32,
        inter_loc: u32,
        h: u32,
        clamp_lim: f32,
        rids_va: u64,
        n_exp_arg: u32,
        active_pairs_for_mxfp: u32,
        fitq2_staged: bool,
        overlap_bank: ?fitq2_experts.Bank,
    ) !void {
        _ = active_pairs_for_mxfp;
        const pairs = m_tokens * tk;
        switch (lay.experts) {
            .fitq2 => |static_bank| {
                var bank = overlap_bank orelse if (fitq2_staged) static_bank.staged() else static_bank;
                if (overlap_bank == null and (m_tokens <= 8 or self.fitq2_joint16 or (util.env.fitq2_preset.active == .off and m_tokens <= 21 and pairs <= fitq2_experts.DecodeStage.max_pairs)) and (m_tokens == 1 or self.fitq2_stage_min_uses != 0)) {
                    if (rk.fitq2_decode_stage) |stage| {
                        const pager = rk.w.fitq2_pager.?;
                        if (pager.idlePrefillBank()) |loan| {
                            bank = try stage.submit(self.device, rk.q, bank, loan, rids_va, pairs);
                            if (stage.wouldClobberLoanCache(pairs, loan.slots, bank.loan_cache_layer)) {
                                pager.invalidatePrefillBankLoanCache();
                            }
                        }
                    }
                }
                const forward = if (rk.fitq2_expert_forward) |*state| state else return error.MissingFitq2Kernels;
                const dispatch: fitq2_experts.Dispatch = mode: {
                    if (m_tokens <= 8 or self.fitq2_joint16) {
                        if (m_tokens < 2 or pairs > 144 or (pairs > 128 and tk != 6)) break :mode .routed;
                        const sort = if (pairs > 128) blk: {
                            const stage = rk.fitq2_decode_stage orelse break :mode .routed;
                            break :blk stage.group24_kernel orelse break :mode .routed;
                        } else rk.k.qwen4_moe_group_small_m orelse break :mode .routed;
                        const groups: fitq2_experts.VerifyGroups = .{
                            .split4 = self.fitq2_ordered_verify,
                            .compact = self.fitq2_compact_groups and (m_tokens <= 4 or self.ranks.len == 4),
                            .grid_y = fitq2_experts.VerifyGroups.gridHeight(
                                self.fitq2_expert48 and self.fitq2_compact_groups,
                                self.ranks.len,
                                self.fitq2_expert48 and !self.is_metal and self.device.gfxTarget(rk.dev_idx) == hal.parseGfxTarget("gfx1030"),
                                m_tokens,
                            ),
                            .groups_va = rk.moe_groups_va,
                            .num_uniq_va = rk.moe_num_uniq_va,
                            .tokens = m_tokens,
                        };
                        try groups.sort(self.device, rk.q, sort, rids_va, tk, bank.n_experts_local);
                        break :mode .{ .grouped_verify = groups };
                    }
                    const sort = rk.k.qwen4_moe_sort_tiles_1cta orelse break :mode .routed;
                    const all_codes = bank.gate_up_codes | bank.down_codes;
                    const has_v4_bm32 = forward.kernels.v4_lo_bm32_bn64 != null and forward.kernels.v4_hi_bm32_bn64 != null;
                    const tile_bm = fitq2_experts.GroupedTiles.selectRows(
                        pairs,
                        bank.n_experts_local,
                        rk.is_rdna2,
                        fitq2_experts.GroupedTiles.allCodesV4(all_codes),
                        has_v4_bm32,
                        fitq2_experts.GroupedTiles.allCodesHaveBm64(&forward.kernels, all_codes),
                    );
                    const tiles: fitq2_experts.GroupedTiles = .{
                        .sorted_ids_va = rk.moe_sorted_ids_va,
                        .cta_info_va = rk.moe_cta_info_va,
                        .num_ctas_va = rk.moe_n_cta_va,
                        .rows = tile_bm,
                    };
                    try tiles.sort(self.device, rk.q, sort, rids_va, m_tokens, tk, bank.n_experts_local);
                    break :mode .{ .grouped_prefill = tiles };
                };
                try forward.submit(self.device, rk.q, bank, rk.norm_out_va, rids_va, rk.routed_out_va, m_tokens, tk, h, inter_loc, clamp_lim, dispatch);
            },
            .trellismx => |tb| {
                try self.sub(rk, rk.k.trellis_input_boundary_i8.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInputArgs{
                    .x_va = rk.norm_out_va,
                    .suh_va = tb.gate_up_suh_va,
                    .out_i8_va = rk.x_i8_va,
                    .out_sc_va = rk.x_sc_va,
                    .m_tokens = m_tokens,
                    .hidden = h,
                });
                const slc1: u32 = if (arch_spec.useSlcForMoe(rk.arch_spec_v, m_tokens, tb.n_experts_local, inter_loc, h, 38)) 1 else 0;
                const slc2: u32 = if (arch_spec.useSlcForMoe(rk.arch_spec_v, m_tokens, tb.n_experts_local, h, inter_loc, 38)) 1 else 0;
                const silu_lim: f32 = if (clamp_lim > 0.0) clamp_lim else 10.0;
                const use_small_m = (m_tokens <= 8 and pairs <= 128);
                if (use_small_m) {
                    try self.sub(rk, rk.k.qwen4_moe_group_small_m.?, .{ 1, 1, 1 }, .{ 64, 1, 1 }, abi.Hix2Qwen4MoeGroupSmallMArgs{
                        .router_ids_va = rids_va,
                        .groups_va = rk.moe_groups_va,
                        .num_uniq_va = rk.moe_num_uniq_va,
                        .pairs = pairs,
                        .top_k = tk,
                        .expert_mod = n_exp_arg,
                        .pad = 2,
                    });
                    // Fused dual-grid w1|w3 (reuses unused lut_e2m1_va=w3_descs_va, lut_e4m3_va=up_buf_va).
                    const gg13 = abi.Hix2Ds41TrellisGemvGroupedArgs{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .descs_va = tb.w1_descs_va,
                        .lut_e2m1_va = tb.w3_descs_va,
                        .lut_e4m3_va = rk.up_buf_va,
                        .groups_va = rk.moe_groups_va,
                        .num_uniq_va = rk.moe_num_uniq_va,
                        .out_va = rk.gate_buf_va,
                        .out_stride = inter_loc,
                        .x_is_pid = 0,
                        .use_slc = slc1,
                        .pad0 = 0,
                    };
                    if (rk.k.trellis_gemv_grouped_i8 != null and (!tb.has_k4 or rk.k.trellis_gemv_grouped_k4 != null)) {
                        try self.sub(rk, rk.k.trellis_gemv_grouped_i8.?, .{ 2 * (inter_loc / 16), pairs, 1 }, .{ 128, 1, 1 }, gg13);
                        if (tb.has_k4) {
                            try self.sub(rk, rk.k.trellis_gemv_grouped_k4.?, .{ 2 * (inter_loc / 16), pairs, 1 }, .{ 128, 1, 1 }, gg13);
                        }
                    } else {
                        try self.sub(rk, rk.k.trellis_gemv_grouped.?, .{ 2 * (inter_loc / 16), pairs, 1 }, .{ 128, 1, 1 }, gg13);
                    }

                    try self.sub(rk, rk.k.trellis_inter_boundary_i8.?, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInterArgs{
                        .gate_va = rk.gate_buf_va,
                        .up_va = rk.up_buf_va,
                        .svh_interleaved_va = tb.svh_interleaved_va,
                        .down_suh_va = tb.down_suh_va,
                        .pre_signs_va = 0,
                        .post_signs_va = 0,
                        .router_ids_va = rids_va,
                        .out_i8_va = rk.x_i8_va,
                        .out_sc_va = rk.x_sc_va,
                        .pairs = pairs,
                        .inter = inter_loc,
                        .n_experts = n_exp_arg,
                        .silu_limit = silu_lim,
                    });
                    const gg2 = abi.Hix2Ds41TrellisGemvGroupedArgs{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .descs_va = tb.w2_descs_va,
                        .lut_e2m1_va = 0,
                        .lut_e4m3_va = 0,
                        .groups_va = rk.moe_groups_va,
                        .num_uniq_va = rk.moe_num_uniq_va,
                        .out_va = rk.routed_out_va,
                        .out_stride = h,
                        .x_is_pid = 1,
                        .use_slc = slc2,
                        .pad0 = 0,
                    };
                    if (rk.k.trellis_gemv_grouped_i8 != null and (!tb.has_k4 or rk.k.trellis_gemv_grouped_k4 != null)) {
                        try self.sub(rk, rk.k.trellis_gemv_grouped_i8.?, .{ h / 16, pairs, 1 }, .{ 128, 1, 1 }, gg2);
                        if (tb.has_k4) {
                            try self.sub(rk, rk.k.trellis_gemv_grouped_k4.?, .{ h / 16, pairs, 1 }, .{ 128, 1, 1 }, gg2);
                        }
                    } else {
                        try self.sub(rk, rk.k.trellis_gemv_grouped.?, .{ h / 16, pairs, 1 }, .{ 128, 1, 1 }, gg2);
                    }
                } else {
                    const tile_bm: u32 = 64;
                    try self.sub(rk, rk.k.qwen4_moe_sort_tiles_1cta.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2MoeSortTilesArgs{
                        .router_ids_va = rids_va,
                        .sorted_ids_va = rk.moe_sorted_ids_va,
                        .cta_info_va = rk.moe_cta_info_va,
                        .num_ctas_va = rk.moe_n_cta_va,
                        .m_tokens = m_tokens,
                        .top_k = tk,
                        .expert_mod = n_exp_arg,
                        .tile_bm = tile_bm,
                    });
                    const max_ctas: u32 = @min(pairs, n_exp_arg) + (pairs + tile_bm - 1) / tile_bm;
                    const mg13 = abi.Hix2Ds41TrellisMoeGemmArgs{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .descs_va = tb.w1_descs_va,
                        .lut_e2m1_va = tb.w3_descs_va,
                        .lut_e4m3_va = rk.up_buf_va,
                        .sorted_ids_va = rk.moe_sorted_ids_va,
                        .cta_info_va = rk.moe_cta_info_va,
                        .num_ctas_va = rk.moe_n_cta_va,
                        .out_va = rk.gate_buf_va,
                        .x_src_div = tk,
                        .out_stride = inter_loc,
                        .expert_mod = n_exp_arg,
                        .use_slc = slc1,
                    };
                    // Split pure-sdot4 K2/K3 (BN=128 double-buffered) from K4 (skip K4 launch when !tb.has_k4).
                    if (rk.k.trellis_moe_gemm_i8 != null and (!tb.has_k4 or rk.k.trellis_moe_gemm_k4 != null)) {
                        try self.sub(rk, rk.k.trellis_moe_gemm_i8.?, .{ 2 * ((inter_loc + 127) / 128), max_ctas, 1 }, .{ 256, 1, 1 }, mg13);
                        if (tb.has_k4) {
                            try self.sub(rk, rk.k.trellis_moe_gemm_k4.?, .{ 2 * ((inter_loc + 63) / 64), max_ctas, 1 }, .{ 256, 1, 1 }, mg13);
                        }
                    } else {
                        try self.sub(rk, rk.k.trellis_moe_gemm.?, .{ 2 * ((inter_loc + 63) / 64), max_ctas, 1 }, .{ 256, 1, 1 }, mg13);
                    }

                    try self.sub(rk, rk.k.trellis_inter_boundary_i8.?, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInterArgs{
                        .gate_va = rk.gate_buf_va,
                        .up_va = rk.up_buf_va,
                        .svh_interleaved_va = tb.svh_interleaved_va,
                        .down_suh_va = tb.down_suh_va,
                        .pre_signs_va = 0,
                        .post_signs_va = 0,
                        .router_ids_va = rids_va,
                        .out_i8_va = rk.x_i8_va,
                        .out_sc_va = rk.x_sc_va,
                        .pairs = pairs,
                        .inter = inter_loc,
                        .n_experts = n_exp_arg,
                        .silu_limit = silu_lim,
                    });
                    const mg2 = abi.Hix2Ds41TrellisMoeGemmArgs{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .descs_va = tb.w2_descs_va,
                        .lut_e2m1_va = 0,
                        .lut_e4m3_va = 0,
                        .sorted_ids_va = rk.moe_sorted_ids_va,
                        .cta_info_va = rk.moe_cta_info_va,
                        .num_ctas_va = rk.moe_n_cta_va,
                        .out_va = rk.routed_out_va,
                        .x_src_div = 1,
                        .out_stride = h,
                        .expert_mod = n_exp_arg,
                        .use_slc = slc2,
                    };
                    if (rk.k.trellis_moe_gemm_i8 != null and (!tb.has_k4 or rk.k.trellis_moe_gemm_k4 != null)) {
                        try self.sub(rk, rk.k.trellis_moe_gemm_i8.?, .{ (h + 127) / 128, max_ctas, 1 }, .{ 256, 1, 1 }, mg2);
                        if (tb.has_k4) {
                            try self.sub(rk, rk.k.trellis_moe_gemm_k4.?, .{ (h + 63) / 64, max_ctas, 1 }, .{ 256, 1, 1 }, mg2);
                        }
                    } else {
                        try self.sub(rk, rk.k.trellis_moe_gemm.?, .{ (h + 63) / 64, max_ctas, 1 }, .{ 256, 1, 1 }, mg2);
                    }
                }
            },
            .hi2v6 => |eb| {
                if (m_tokens <= 8 and pairs <= 128) {
                    const ga = abi.Hix2Qwen4MoeGroupSmallMArgs{
                        .router_ids_va = rids_va,
                        .groups_va = rk.moe_groups_va,
                        .num_uniq_va = rk.moe_num_uniq_va,
                        .pairs = pairs,
                        .top_k = tk,
                        .expert_mod = n_exp_arg,
                        .pad = 2,
                    };
                    try self.sub(rk, rk.k.qwen4_moe_group_small_m.?, .{ 1, 1, 1 }, .{ 64, 1, 1 }, ga);
                    const k_fast_grp_mask: u64 = (@as(u64, 1) << 1) | (@as(u64, 1) << 2) | (@as(u64, 1) << 5) |
                        (@as(u64, 1) << 6) | (@as(u64, 1) << 17) | (@as(u64, 1) << 33);
                    const k_skip_fast_shard_bit: u32 = 1 << 4;
                    const can_fast_grp = eb.all_soa and !eb.has_cb3 and !eb.has_blk_scales and rk.k.v6_gemv_a8_soa_fast_grouped != null;
                    const slc1: u32 = hi2_cache_hint.hi2V6CacheHintBitsWithMode(
                        rk.arch_spec_v,
                        m_tokens,
                        arch_spec.useSlcForMoe(rk.arch_spec_v, m_tokens, eb.n_experts_local, inter_loc, h, arch_spec.hi2V6BpwX16(eb.desc0_w1.n_words)),
                        self.dlc_bypass_mode,
                    );
                    const slc2: u32 = hi2_cache_hint.hi2V6CacheHintBitsWithMode(
                        rk.arch_spec_v,
                        m_tokens,
                        arch_spec.useSlcForMoe(rk.arch_spec_v, m_tokens, eb.n_experts_local, h, inter_loc, arch_spec.hi2V6BpwX16(eb.desc0_w2.n_words)),
                        self.dlc_bypass_mode,
                    );
                    const use_slc1 = arch_spec.v5GemvUseSlcFlags((slc1 & 1) != 0, false, util.env.isKirPrefetchEnabled()) |
                        (slc1 & hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL);
                    const submit_grp = struct {
                        fn run(
                            s: *const Runner,
                            rk_p: *const RankState,
                            mask: u64,
                            can_fast: bool,
                            fast_mask: u64,
                            skip_bit: u32,
                            grid_x: u32,
                            pairs_u: u32,
                            base_args: abi.Hix2V5GemvA8GroupedArgs,
                        ) !void {
                            if (can_fast and mask == (@as(u64, 1) << 6) and rk_p.k.v6_gemv_a8_cid6_soa_grouped != null) {
                                try s.sub(rk_p, rk_p.k.v6_gemv_a8_cid6_soa_grouped.?, .{ grid_x, pairs_u, 1 }, .{ 128, 1, 1 }, base_args);
                            } else if (can_fast and mask != 0 and (mask & ~fast_mask) == 0) {
                                try s.sub(rk_p, rk_p.k.v6_gemv_a8_soa_fast_grouped.?, .{ grid_x, pairs_u, 1 }, .{ 128, 1, 1 }, base_args);
                            } else if (can_fast and (mask & fast_mask) != 0) {
                                // Per-expert fast routing: fast shards run on 128t kernel; remaining experts skip them on 256t fallback.
                                try s.sub(rk_p, rk_p.k.v6_gemv_a8_soa_fast_grouped.?, .{ grid_x, pairs_u, 1 }, .{ 128, 1, 1 }, base_args);
                                var slow_args = base_args;
                                slow_args.use_slc |= skip_bit;
                                try s.sub(rk_p, rk_p.k.v6_gemv_a8_grouped.?, .{ grid_x, pairs_u, 1 }, .{ 256, 1, 1 }, slow_args);
                            } else {
                                try s.sub(rk_p, rk_p.k.v6_gemv_a8_grouped.?, .{ grid_x, pairs_u, 1 }, .{ 256, 1, 1 }, base_args);
                            }
                        }
                    }.run;
                    const g1 = abi.Hix2V5GemvA8GroupedArgs{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .desc_va = eb.w1_descs_va,
                        .groups_va = rk.moe_groups_va,
                        .num_uniq_va = rk.moe_num_uniq_va,
                        .out_va = rk.gate_buf_va,
                        .out_stride = inter_loc,
                        .out_f32 = 0,
                        .use_slc = use_slc1,
                        .x_is_pid = 0,
                    };
                    try submit_grp(self, rk, eb.w1_cid_mask, can_fast_grp, k_fast_grp_mask, k_skip_fast_shard_bit, (inter_loc + 15) / 16, pairs, g1);
                    const g3 = abi.Hix2V5GemvA8GroupedArgs{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .desc_va = eb.w3_descs_va,
                        .groups_va = rk.moe_groups_va,
                        .num_uniq_va = rk.moe_num_uniq_va,
                        .out_va = rk.up_buf_va,
                        .out_stride = inter_loc,
                        .out_f32 = 0,
                        .use_slc = use_slc1,
                        .x_is_pid = 0,
                    };
                    try submit_grp(self, rk, eb.w3_cid_mask, can_fast_grp, k_fast_grp_mask, k_skip_fast_shard_bit, (inter_loc + 15) / 16, pairs, g3);

                    if (eb.has_variable_inter and rk.k.ds41_clamped_swiglu_fwht_i8_cta != null and rk.k.qwen4_moe_sort_tiles_1cta != null and (inter_loc & 127) == 0 and rk.w.mc.hi2_rot_in <= 128) {
                        const sa_s = abi.Hix2MoeSortTilesArgs{
                            .router_ids_va = rids_va,
                            .sorted_ids_va = rk.moe_sorted_ids_va,
                            .cta_info_va = rk.moe_cta_info_va,
                            .num_ctas_va = rk.moe_n_cta_va,
                            .m_tokens = m_tokens,
                            .top_k = tk,
                            .expert_mod = n_exp_arg,
                            .tile_bm = 32,
                        };
                        try self.sub(rk, rk.k.qwen4_moe_sort_tiles_1cta.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, sa_s);
                        const max_ctas_s: u32 = @min(pairs, n_exp_arg) + (pairs + 31) / 32;
                        try self.sub(rk, rk.k.ds41_clamped_swiglu_fwht_i8_cta.?, .{ max_ctas_s, 8, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41ClampedSwigluFwhtCtaArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_i8_va = rk.x_i8_va,
                            .out_sc_va = rk.x_sc_va,
                            .sorted_ids_va = rk.moe_sorted_ids_va,
                            .cta_info_va = rk.moe_cta_info_va,
                            .num_ctas_va = rk.moe_n_cta_va,
                            .n_rows = pairs,
                            .inter_dim = inter_loc,
                            .in_stride = inter_loc,
                            .rot_in = rk.w.mc.hi2_rot_in,
                            .col_off = eb.w2_col_off,
                            .seed = rk.w.mc.hi2_col_seed,
                            .limit = clamp_lim,
                            .pad0 = 0,
                            .w2_descs_va = eb.w2_descs_va,
                            .expert_mod = n_exp_arg,
                            .pad1 = 0,
                        });
                    } else if (eb.has_variable_inter) {
                        return error.MissingKernel;
                    } else if (rk.k.ds41_clamped_swiglu_fwht_i8_w32 != null and inter_loc <= 512 and (inter_loc & 127) == 0 and rk.w.mc.hi2_rot_in <= 128) {
                        try self.sub(rk, rk.k.ds41_clamped_swiglu_fwht_i8_w32.?, .{ (pairs + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluFwhtArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_i8_va = rk.x_i8_va,
                            .out_sc_va = rk.x_sc_va,
                            .n_rows = pairs,
                            .inter_dim = inter_loc,
                            .in_stride = inter_loc,
                            .rot_in = rk.w.mc.hi2_rot_in,
                            .col_off = eb.w2_col_off,
                            .seed = rk.w.mc.hi2_col_seed,
                            .limit = clamp_lim,
                            .pad0 = 0,
                        });
                    } else if (rk.k.ds41_clamped_swiglu_fwht_i8 != null and (inter_loc & 127) == 0 and rk.w.mc.hi2_rot_in <= 128) {
                        try self.sub(rk, rk.k.ds41_clamped_swiglu_fwht_i8.?, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluFwhtArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_i8_va = rk.x_i8_va,
                            .out_sc_va = rk.x_sc_va,
                            .n_rows = pairs,
                            .inter_dim = inter_loc,
                            .in_stride = inter_loc,
                            .rot_in = rk.w.mc.hi2_rot_in,
                            .col_off = eb.w2_col_off,
                            .seed = rk.w.mc.hi2_col_seed,
                            .limit = clamp_lim,
                            .pad0 = 0,
                        });
                    } else {
                        try self.sub(rk, rk.k.clamped_swiglu, .{ (pairs * inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_va = rk.gate_buf_va,
                            .n_rows = pairs,
                            .inter_dim = inter_loc,
                            .in_stride = inter_loc,
                            .out_stride = inter_loc,
                            .limit = clamp_lim,
                            .pad0 = 0,
                        });
                        try self.quantizeActWithOff(rk, rk.gate_buf_va, pairs, inter_loc, eb.w2_col_off, rk.x_i8_va, rk.x_sc_va);
                    }

                    const g2 = abi.Hix2V5GemvA8GroupedArgs{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .desc_va = eb.w2_descs_va,
                        .groups_va = rk.moe_groups_va,
                        .num_uniq_va = rk.moe_num_uniq_va,
                        .out_va = rk.routed_out_va,
                        .out_stride = h,
                        .out_f32 = arch_spec.v5GemmOutF32FlagsWithXStride(false, false, if (eb.has_variable_inter) inter_loc else 0),
                        .use_slc = arch_spec.v5GemvUseSlcFlags((slc2 & 1) != 0, false, util.env.isKirPrefetchEnabled()) |
                            (slc2 & hi2_cache_hint.HI2V6_CACHE_HINT_DLC_BYPASS_MALL),
                        .x_is_pid = 1,
                    };
                    try submit_grp(self, rk, eb.w2_cid_mask, can_fast_grp, k_fast_grp_mask, k_skip_fast_shard_bit, (h + 15) / 16, pairs, g2);
                } else {
                    const can_bn128 = (m_tokens >= 64 and
                        eb.all_soa and !eb.has_cb3 and !eb.has_blk_scales and
                        (inter_loc & 127) == 0 and (h & 127) == 0 and
                        (rk.k.v6_pf_dot4_32x128x64_soa != null or rk.k.v6_gemm_a8_bm32_bn128_soa != null or rk.k.v6_gemm_a8_bm64_bn128_soa != null));
                    const use_pf_32x128_soa = can_bn128 and rk.k.v6_pf_dot4_32x128x64_soa != null;
                    const sel_bm = if (can_bn128 and !use_pf_32x128_soa) arch_spec.selectPfDot4Bm(rk.arch_spec_v, m_tokens, inter_loc, rk.live_cus) else 0;
                    const use_bm64_bn128 = can_bn128 and !use_pf_32x128_soa and sel_bm == 64 and rk.k.v6_gemm_a8_bm64_bn128_soa != null;
                    const use_bm32_bn128 = can_bn128 and !use_pf_32x128_soa and !use_bm64_bn128 and rk.k.v6_gemm_a8_bm32_bn128_soa != null;
                    const use_bn128 = use_pf_32x128_soa or use_bm64_bn128 or use_bm32_bn128;
                    const tile_bm: u32 = if (use_bm64_bn128) 64 else if (use_pf_32x128_soa or use_bm32_bn128) 32 else if (m_tokens >= 768) 64 else 16;
                    const sa = abi.Hix2MoeSortTilesArgs{
                        .router_ids_va = rids_va,
                        .sorted_ids_va = rk.moe_sorted_ids_va,
                        .cta_info_va = rk.moe_cta_info_va,
                        .num_ctas_va = rk.moe_n_cta_va,
                        .m_tokens = m_tokens,
                        .top_k = tk,
                        .expert_mod = n_exp_arg,
                        .tile_bm = tile_bm,
                    };
                    try self.sub(rk, rk.k.qwen4_moe_sort_tiles_1cta.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, sa);

                    const max_ctas: u32 = @min(pairs, n_exp_arg) + (pairs + tile_bm - 1) / tile_bm;
                    const gk = if (use_pf_32x128_soa) rk.k.v6_pf_dot4_32x128x64_soa.? else if (use_bm64_bn128) rk.k.v6_gemm_a8_bm64_bn128_soa.? else if (use_bm32_bn128) rk.k.v6_gemm_a8_bm32_bn128_soa.? else if (tile_bm == 64) rk.k.v6_gemm_a8_bm64.? else rk.k.v6_gemm_a8_bm16.?;
                    const blk: u32 = if (use_pf_32x128_soa or use_bm64_bn128) 256 else if (use_bm32_bn128) 128 else if (tile_bm == 64 or rk.is_rdna3) 128 else 64;

                    const mm1 = abi.Hix2V5GemmA8Args{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .sorted_ids_va = rk.moe_sorted_ids_va,
                        .cta_info_va = rk.moe_cta_info_va,
                        .num_ctas_va = rk.moe_n_cta_va,
                        .descs_va = eb.w1_descs_va,
                        .out_va = rk.gate_buf_va,
                        .pairs = pairs,
                        .x_src_div = tk,
                        .out_stride = inter_loc,
                        .expert_mod = n_exp_arg,
                        .out_f32 = arch_spec.v5GemmOutF32Flags(false, util.env.isKirPrefetchEnabled()),
                        .split_k = 0,
                    };
                    const gx13: u32 = if (use_bn128) (inter_loc + 127) / 128 else max_ctas;
                    const gy13: u32 = if (use_bn128) max_ctas else (inter_loc + 15) / 16;
                    var mm3 = mm1;
                    mm3.descs_va = eb.w3_descs_va;
                    mm3.out_va = rk.up_buf_va;
                    const k_dual_fast_mask: u64 = (@as(u64, 1) << 1) | (@as(u64, 1) << 2) | (@as(u64, 1) << 5) |
                        (@as(u64, 1) << 6) | (@as(u64, 1) << 17) | (@as(u64, 1) << 33);
                    const w13_dual_mask = eb.w1_cid_mask | eb.w3_cid_mask;
                    const use_hybrid_dual_w13 = use_pf_32x128_soa and !eb.has_cb3 and !eb.has_blk_scales and
                        w13_dual_mask != 0 and (w13_dual_mask & ~k_dual_fast_mask) == 0 and
                        rk.k.v6_pf_dot4_64x128x64_soa_fast != null and rk.k.v6_pf_dot4_32x128x64_soa_fast_dual != null;
                    if (use_hybrid_dual_w13) {
                        const d13 = abi.Hix2V6GemmA8DualArgs{
                            .base = mm1,
                            .descs3_va = eb.w3_descs_va,
                            .out3_va = rk.up_buf_va,
                        };
                        try self.sub(rk, rk.k.v6_pf_dot4_64x128x64_soa_fast.?, .{ 2 * gx13, max_ctas, 1 }, .{ 256, 1, 1 }, d13);
                        try self.sub(rk, rk.k.v6_pf_dot4_32x128x64_soa_fast_dual.?, .{ 2 * gx13, max_ctas, 1 }, .{ 256, 1, 1 }, d13);
                    } else if (use_pf_32x128_soa) {
                        try self.submitRdnaMoe32x128Soa(rk, mm1, gx13, max_ctas, eb.w1_cid_mask, eb.has_cb3, eb.has_blk_scales);
                        try self.submitRdnaMoe32x128Soa(rk, mm3, gx13, max_ctas, eb.w3_cid_mask, eb.has_cb3, eb.has_blk_scales);
                    } else {
                        try self.sub(rk, gk, .{ gx13, gy13, 1 }, .{ blk, 1, 1 }, mm1);
                        try self.sub(rk, gk, .{ gx13, gy13, 1 }, .{ blk, 1, 1 }, mm3);
                    }

                    if (rk.k.ds41_clamped_swiglu_fwht_i8_cta != null and (inter_loc & 127) == 0 and rk.w.mc.hi2_rot_in <= 128) {
                        try self.sub(rk, rk.k.ds41_clamped_swiglu_fwht_i8_cta.?, .{ max_ctas, 8, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41ClampedSwigluFwhtCtaArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_i8_va = rk.x_i8_va,
                            .out_sc_va = rk.x_sc_va,
                            .sorted_ids_va = rk.moe_sorted_ids_va,
                            .cta_info_va = rk.moe_cta_info_va,
                            .num_ctas_va = rk.moe_n_cta_va,
                            .n_rows = pairs,
                            .inter_dim = inter_loc,
                            .in_stride = inter_loc,
                            .rot_in = rk.w.mc.hi2_rot_in,
                            .col_off = eb.w2_col_off,
                            .seed = rk.w.mc.hi2_col_seed,
                            .limit = clamp_lim,
                            .pad0 = 0,
                            .w2_descs_va = if (eb.has_variable_inter) eb.w2_descs_va else 0,
                            .expert_mod = n_exp_arg,
                            .pad1 = 0,
                        });
                    } else if (eb.has_variable_inter) {
                        return error.MissingKernel;
                    } else if (rk.k.ds41_clamped_swiglu_fwht_i8 != null and (inter_loc & 127) == 0 and rk.w.mc.hi2_rot_in <= 128) {
                        try self.sub(rk, rk.k.ds41_clamped_swiglu_fwht_i8.?, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluFwhtArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_i8_va = rk.x_i8_va,
                            .out_sc_va = rk.x_sc_va,
                            .n_rows = pairs,
                            .inter_dim = inter_loc,
                            .in_stride = inter_loc,
                            .rot_in = rk.w.mc.hi2_rot_in,
                            .col_off = eb.w2_col_off,
                            .seed = rk.w.mc.hi2_col_seed,
                            .limit = clamp_lim,
                            .pad0 = 0,
                        });
                    } else {
                        try self.sub(rk, rk.k.clamped_swiglu, .{ (pairs * inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_va = rk.gate_buf_va,
                            .n_rows = pairs,
                            .inter_dim = inter_loc,
                            .in_stride = inter_loc,
                            .out_stride = inter_loc,
                            .limit = clamp_lim,
                            .pad0 = 0,
                        });
                        try self.quantizeActWithOff(rk, rk.gate_buf_va, pairs, inter_loc, eb.w2_col_off, rk.x_i8_va, rk.x_sc_va);
                    }

                    const mm2 = abi.Hix2V5GemmA8Args{
                        .x_i8_va = rk.x_i8_va,
                        .x_sc_va = rk.x_sc_va,
                        .sorted_ids_va = rk.moe_sorted_ids_va,
                        .cta_info_va = rk.moe_cta_info_va,
                        .num_ctas_va = rk.moe_n_cta_va,
                        .descs_va = eb.w2_descs_va,
                        .out_va = rk.routed_out_va,
                        .pairs = pairs,
                        .x_src_div = 1,
                        .out_stride = h,
                        .expert_mod = n_exp_arg,
                        .out_f32 = arch_spec.v5GemmOutF32FlagsWithXStride(false, util.env.isKirPrefetchEnabled(), if (eb.has_variable_inter) inter_loc else 0),
                        .split_k = 0,
                    };
                    const gx2: u32 = if (use_bn128) (h + 127) / 128 else max_ctas;
                    const gy2: u32 = if (use_bn128) max_ctas else (h + 15) / 16;
                    const use_hybrid_w2 = use_pf_32x128_soa and !eb.has_cb3 and !eb.has_blk_scales and
                        eb.w2_cid_mask != 0 and (eb.w2_cid_mask & ~k_dual_fast_mask) == 0 and
                        rk.k.v6_pf_dot4_64x128x64_soa_fast != null and rk.k.v6_pf_dot4_32x128x64_soa_fast_dual != null;
                    if (use_hybrid_w2) {
                        const d2 = abi.Hix2V6GemmA8DualArgs{
                            .base = mm2,
                            .descs3_va = 0,
                            .out3_va = 0,
                        };
                        try self.sub(rk, rk.k.v6_pf_dot4_64x128x64_soa_fast.?, .{ gx2, max_ctas, 1 }, .{ 256, 1, 1 }, d2);
                        try self.sub(rk, rk.k.v6_pf_dot4_32x128x64_soa_fast_dual.?, .{ gx2, max_ctas, 1 }, .{ 256, 1, 1 }, d2);
                    } else if (use_pf_32x128_soa) {
                        try self.submitRdnaMoe32x128Soa(rk, mm2, gx2, max_ctas, eb.w2_cid_mask, eb.has_cb3, eb.has_blk_scales);
                    } else {
                        try self.sub(rk, gk, .{ gx2, gy2, 1 }, .{ blk, 1, 1 }, mm2);
                    }
                }
            },
            .mxfp => |eb| {
                const use_gemv = (m_tokens <= 8);
                const use_16 = (!use_gemv and (pairs < n_exp_arg * 24) and
                    (if (eb.is_mxfp8) rk.k.mxfp8_moe_w8a16_gemm_16x128 != null else rk.k.mxfp4_moe_gemm_16x128_f16 != null));
                const bm: u32 = if (use_gemv) 4 else if (use_16) 16 else 32;
                const sa = abi.Hix2Mistral5MoeSortArgs{
                    .router_ids_va = rids_va,
                    .sorted_ids_va = rk.moe_sorted_ids_va,
                    .expert_ids_va = rk.moe_expert_ids_va,
                    .num_tokens_post_padded_va = rk.moe_n_pad_va,
                    .m_tokens = m_tokens,
                    .top_k = tk,
                    .num_experts = n_exp_arg,
                    .tile_bm = bm,
                };
                try self.sub(rk, rk.k.mxfp_moe_sort_1cta.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, sa);

                const max_blks: u32 = @min(pairs, n_exp_arg) + (pairs + bm - 1) / bm;
                const spec = arch_spec.specForGfxTarget(self.device.gfxTarget(rk.dev_idx));
                const bpw: u32 = if (eb.is_mxfp8) 132 else 68;
                const slc1: u32 = if (arch_spec.useSlcForMoe(spec, m_tokens, eb.n_vram_slots, inter_loc, h, bpw)) 1 else 0;
                const slc2: u32 = if (arch_spec.useSlcForMoe(spec, m_tokens, eb.n_vram_slots, h, inter_loc, bpw)) 1 else 0;

                if (eb.is_mxfp8) {
                    const m1 = abi.Hix2Mxfp8MoeArgs{
                        .a_va = rk.norm_out_va,
                        .a_scale_va = 0,
                        .c_va = rk.gate_buf_va,
                        .b_q_va = eb.w1_q_va,
                        .b_scale_va = eb.w1_sc_va,
                        .topk_weights_va = 0,
                        .sorted_token_ids_va = rk.moe_sorted_ids_va,
                        .expert_ids_va = rk.moe_expert_ids_va,
                        .num_tokens_post_padded_va = rk.moe_n_pad_va,
                        .size_m = m_tokens,
                        .size_n = inter_loc,
                        .size_k = h,
                        .group_size = eb.group_size,
                        .scale_mode = eb.scale_mode,
                        .top_k = tk,
                        .expert_weight_stride = eb.w1_q_stride_bytes,
                        .expert_scales_stride = eb.w1_sc_stride,
                        .a_scale_k_groups = 0,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .out_f32 = 0,
                        .use_slc = slc1,
                    };
                    var m3 = m1;
                    m3.b_q_va = eb.w3_q_va;
                    m3.b_scale_va = eb.w3_sc_va;
                    m3.c_va = rk.up_buf_va;

                    const can_fp8_128 = (!use_gemv and (h % 32 == 0) and (eb.group_size >= 16 and eb.group_size % 16 == 0) and (rk.k.mxfp8_moe_w8a16_gemm_32x128 != null or rk.k.mxfp8_moe_w8a16_gemm_16x128 != null));
                    const can_fp8_128_w2 = (!use_gemv and (inter_loc % 32 == 0) and (eb.group_size >= 16 and eb.group_size % 16 == 0) and (rk.k.mxfp8_moe_w8a16_gemm_32x128 != null or rk.k.mxfp8_moe_w8a16_gemm_16x128 != null));
                    const fp8_gemm_128 = if (bm == 16) (rk.k.mxfp8_moe_w8a16_gemm_16x128 orelse rk.k.mxfp8_moe_w8a16_gemm_32x128) else (rk.k.mxfp8_moe_w8a16_gemm_32x128 orelse rk.k.mxfp8_moe_w8a16_gemm_16x128);
                    if (use_gemv) {
                        try self.sub(rk, rk.k.mxfp8_moe_w8a16_gemv.?, .{ (inter_loc + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, m1);
                        try self.sub(rk, rk.k.mxfp8_moe_w8a16_gemv.?, .{ (inter_loc + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, m3);
                    } else if (can_fp8_128 and fp8_gemm_128 != null) {
                        try self.sub(rk, fp8_gemm_128.?, .{ (inter_loc + 127) / 128, max_blks, 1 }, .{ 256, 1, 1 }, m1);
                        try self.sub(rk, fp8_gemm_128.?, .{ (inter_loc + 127) / 128, max_blks, 1 }, .{ 256, 1, 1 }, m3);
                    } else {
                        try self.sub(rk, rk.k.mxfp8_moe_w8a16_gemm.?, .{ (inter_loc + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, m1);
                        try self.sub(rk, rk.k.mxfp8_moe_w8a16_gemm.?, .{ (inter_loc + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, m3);
                    }
                    try self.sub(rk, rk.k.clamped_swiglu, .{ (pairs * inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                        .gate_va = rk.gate_buf_va,
                        .up_va = rk.up_buf_va,
                        .out_va = rk.gate_buf_va,
                        .n_rows = pairs,
                        .inter_dim = inter_loc,
                        .in_stride = inter_loc,
                        .out_stride = inter_loc,
                        .limit = clamp_lim,
                        .pad0 = 0,
                    });
                    const m2 = abi.Hix2Mxfp8MoeArgs{
                        .a_va = rk.gate_buf_va,
                        .a_scale_va = 0,
                        .c_va = rk.routed_out_va,
                        .b_q_va = eb.w2_q_va,
                        .b_scale_va = eb.w2_sc_va,
                        .topk_weights_va = 0,
                        .sorted_token_ids_va = rk.moe_sorted_ids_va,
                        .expert_ids_va = rk.moe_expert_ids_va,
                        .num_tokens_post_padded_va = rk.moe_n_pad_va,
                        .size_m = pairs,
                        .size_n = h,
                        .size_k = inter_loc,
                        .group_size = eb.group_size,
                        .scale_mode = eb.scale_mode,
                        .top_k = 1,
                        .expert_weight_stride = eb.w2_q_stride_bytes,
                        .expert_scales_stride = eb.w2_sc_stride,
                        .a_scale_k_groups = 0,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .out_f32 = 0,
                        .use_slc = slc2,
                    };
                    if (use_gemv) {
                        try self.sub(rk, rk.k.mxfp8_moe_w8a16_gemv.?, .{ (h + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, m2);
                    } else if (can_fp8_128_w2 and fp8_gemm_128 != null) {
                        try self.sub(rk, fp8_gemm_128.?, .{ (h + 127) / 128, max_blks, 1 }, .{ 256, 1, 1 }, m2);
                    } else {
                        try self.sub(rk, rk.k.mxfp8_moe_w8a16_gemm.?, .{ (h + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, m2);
                    }
                } else {
                    const m1 = abi.Hix2Mxfp4MoeArgs{
                        .a_va = rk.norm_out_va,
                        .a_scale_va = 0,
                        .b_q_va = eb.w1_q_va,
                        .b_scale_va = eb.w1_sc_va,
                        .c_va = rk.gate_buf_va,
                        .sorted_token_ids_va = rk.moe_sorted_ids_va,
                        .expert_ids_va = rk.moe_expert_ids_va,
                        .num_tokens_post_padded_va = rk.moe_n_pad_va,
                        .topk_weights_va = 0,
                        .size_m = m_tokens,
                        .size_n = inter_loc,
                        .size_k = h,
                        .top_k = tk,
                        .expert_weight_stride = eb.w1_q_stride_bytes / 4,
                        .expert_scales_stride = eb.w1_sc_stride,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .out_f32 = 0,
                        .use_slc = slc1,
                    };
                    var m3 = m1;
                    m3.b_q_va = eb.w3_q_va;
                    m3.b_scale_va = eb.w3_sc_va;
                    m3.c_va = rk.up_buf_va;

                    const can_fp4_128 = (!use_gemv and (h % 32 == 0) and (rk.k.mxfp4_moe_gemm_32x128_f16 != null or rk.k.mxfp4_moe_gemm_16x128_f16 != null));
                    const can_fp4_128_w2 = (!use_gemv and (inter_loc % 32 == 0) and (rk.k.mxfp4_moe_gemm_32x128_f16 != null or rk.k.mxfp4_moe_gemm_16x128_f16 != null));
                    const fp4_gemm_128 = if (bm == 16) (rk.k.mxfp4_moe_gemm_16x128_f16 orelse rk.k.mxfp4_moe_gemm_32x128_f16) else (rk.k.mxfp4_moe_gemm_32x128_f16 orelse rk.k.mxfp4_moe_gemm_16x128_f16);
                    if (use_gemv) {
                        try self.sub(rk, rk.k.mxfp4_moe_gemv_f16.?, .{ (inter_loc + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, m1);
                        try self.sub(rk, rk.k.mxfp4_moe_gemv_f16.?, .{ (inter_loc + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, m3);
                    } else if (can_fp4_128 and fp4_gemm_128 != null) {
                        try self.sub(rk, fp4_gemm_128.?, .{ (inter_loc + 127) / 128, max_blks, 1 }, .{ 256, 1, 1 }, m1);
                        try self.sub(rk, fp4_gemm_128.?, .{ (inter_loc + 127) / 128, max_blks, 1 }, .{ 256, 1, 1 }, m3);
                    } else {
                        try self.sub(rk, rk.k.mxfp4_moe_gemm_f16.?, .{ (inter_loc + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, m1);
                        try self.sub(rk, rk.k.mxfp4_moe_gemm_f16.?, .{ (inter_loc + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, m3);
                    }
                    try self.sub(rk, rk.k.clamped_swiglu, .{ (pairs * inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                        .gate_va = rk.gate_buf_va,
                        .up_va = rk.up_buf_va,
                        .out_va = rk.gate_buf_va,
                        .n_rows = pairs,
                        .inter_dim = inter_loc,
                        .in_stride = inter_loc,
                        .out_stride = inter_loc,
                        .limit = clamp_lim,
                        .pad0 = 0,
                    });
                    const m2 = abi.Hix2Mxfp4MoeArgs{
                        .a_va = rk.gate_buf_va,
                        .a_scale_va = 0,
                        .b_q_va = eb.w2_q_va,
                        .b_scale_va = eb.w2_sc_va,
                        .c_va = rk.routed_out_va,
                        .sorted_token_ids_va = rk.moe_sorted_ids_va,
                        .expert_ids_va = rk.moe_expert_ids_va,
                        .num_tokens_post_padded_va = rk.moe_n_pad_va,
                        .topk_weights_va = 0,
                        .size_m = pairs,
                        .size_n = h,
                        .size_k = inter_loc,
                        .top_k = 1,
                        .expert_weight_stride = eb.w2_q_stride_bytes / 4,
                        .expert_scales_stride = eb.w2_sc_stride,
                        .mul_topk_weight = 0,
                        .output_topk = 0,
                        .out_f32 = 0,
                        .use_slc = slc2,
                    };
                    if (use_gemv) {
                        try self.sub(rk, rk.k.mxfp4_moe_gemv_f16.?, .{ (h + 1) / 2, max_blks, 1 }, .{ 64, 1, 1 }, m2);
                    } else if (can_fp4_128_w2 and fp4_gemm_128 != null) {
                        try self.sub(rk, fp4_gemm_128.?, .{ (h + 127) / 128, max_blks, 1 }, .{ 256, 1, 1 }, m2);
                    } else {
                        try self.sub(rk, rk.k.mxfp4_moe_gemm_f16.?, .{ (h + 63) / 64, max_blks, 1 }, .{ 128, 1, 1 }, m2);
                    }
                }
            },
        }
    }

    fn submitKvPublishSlot(
        self: *const Runner,
        rk: *const RankState,
        rkv: *const RankKvState,
        lay: *const weights_mod.LayerWeights,
        slot_m: u32,
        slot_pos: u32,
        comp_kv_tmp_va: u64,
        comp_gate_tmp_va: u64,
        patches_out: ?*std.ArrayList(DecodePatch),
        active_graph: *const ?aql_graph.AqlGraph,
    ) !void {
        const mc = &self.ranks[0].w.mc;
        const head_dim = mc.head_dim;
        const idx_dim = mc.indexer_head_dim;
        const eps = mc.rms_norm_eps;
        const ratio = lay.compress_ratio;
        const mtl = rk.k.metal;
        const can_record_patch = (patches_out != null);
        const owner = lay.kv_source_slot.?;
        const comp = lay.compressor.?;
        const idxr = lay.indexer.?;

        var new_rows: u32 = 0;
        const row_start: u32 = slot_pos / ratio;
        const main_stage_base: u64 = if (rkv.usesMainKvStage())
            rk.comp_kv_stage_va
        else if (rkv.kv_stream) |*ks|
            ks.hostOwnerVa(owner) + @as(u64, row_start) * head_dim * 2
        else
            rkv.main_kv_vas[owner] + @as(u64, row_start) * head_dim * 2;
        if (ratio == 1) {
            new_rows = slot_m;
            const cp_elems = slot_m * head_dim;
            try self.sub(rk, rk.k.copy_rows, .{ (cp_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                .src_va = comp_kv_tmp_va,
                .dst_va = main_stage_base,
                .n_elems = cp_elems,
                .pad0 = 0,
            });
            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_copy_dst, .owner = @intCast(owner), .ratio = ratio });
        } else {
            var tok_off: u32 = 0;
            if ((slot_pos & 1) == 1) {
                try self.sub(rk, rk.k.copy_rows, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                    .src_va = comp_kv_tmp_va,
                    .dst_va = rkv.partial_kv_vas[owner] + head_dim * 2,
                    .n_elems = head_dim,
                    .pad0 = 0,
                });
                try self.sub(rk, rk.k.copy_rows, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                    .src_va = comp_gate_tmp_va,
                    .dst_va = rkv.partial_gate_vas[owner] + head_dim * 2,
                    .n_elems = head_dim,
                    .pad0 = 0,
                });
                try self.sub(rk, rk.k.compress_pool, .{ 1, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CompressPoolArgs{
                    .kv_pairs_va = rkv.partial_kv_vas[owner],
                    .gate_pairs_va = rkv.partial_gate_vas[owner],
                    .out_va = main_stage_base,
                    .n_pairs = 1,
                    .hidden = head_dim,
                });
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_comp_out, .owner = @intCast(owner), .ratio = ratio });
                new_rows += 1;
                tok_off = 1;
            }
            const rem = slot_m - tok_off;
            const rem_pairs = rem / 2;
            if (rem_pairs > 0) {
                const tok_byte = @as(u64, tok_off) * head_dim * 2;
                try self.sub(rk, rk.k.compress_pool, .{ rem_pairs, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CompressPoolArgs{
                    .kv_pairs_va = comp_kv_tmp_va + tok_byte,
                    .gate_pairs_va = comp_gate_tmp_va + tok_byte,
                    .out_va = main_stage_base + @as(u64, new_rows) * head_dim * 2,
                    .n_pairs = rem_pairs,
                    .hidden = head_dim,
                });
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_comp_out, .owner = @intCast(owner), .row_delta = @intCast(new_rows), .ratio = ratio });
                new_rows += rem_pairs;
            }
            if ((rem & 1) == 1) {
                const tail_byte = @as(u64, slot_m - 1) * head_dim * 2;
                try self.sub(rk, rk.k.copy_rows, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                    .src_va = comp_kv_tmp_va + tail_byte,
                    .dst_va = rkv.partial_kv_vas[owner],
                    .n_elems = head_dim,
                    .pad0 = 0,
                });
                try self.sub(rk, rk.k.copy_rows, .{ (head_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                    .src_va = comp_gate_tmp_va + tail_byte,
                    .dst_va = rkv.partial_gate_vas[owner],
                    .n_elems = head_dim,
                    .pad0 = 0,
                });
            }
        }

        if (new_rows > 0) {
            if (rkv.index_scratch_rows != 0 and (can_record_patch or !rk.use_i8_idx or
                rkv.index_k_i8_vas[owner] == 0 or rkv.index_k_sc_vas[owner] == 0 or
                rk.k.indexer_quant_i8 == null)) return error.InvalidArgs;
            const idx_dst_va = rkv.index_k_vas[owner] + try indexProjectionOffset(
                rkv.index_scratch_rows,
                row_start,
                new_rows,
                rkv.owner_caps[owner],
                idx_dim,
            );
            const main_dst_va = main_stage_base;
            try self.sub(rk, rk.k.rmsnorm, .{ new_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                .x_va = main_dst_va,
                .w_va = comp.norm_va,
                .out_va = main_dst_va,
                .m_tokens = new_rows,
                .hidden = head_dim,
                .in_stride = head_dim,
                .out_stride = head_dim,
                .w_is_bf16 = @intFromBool(comp.norm_is_bf16),
                .in_is_f32 = 0,
                .out_is_f32 = 0,
                .eps = eps,
            });
            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rmsnorm, .owner = @intCast(owner), .ratio = ratio });

            if (rk.w.quant_mode == .hi2_v6 or (!self.is_metal and rk.w.quant_mode == .trellismx)) {
                try self.quantizeAct(rk, main_dst_va, new_rows, head_dim, rk.x_i8_va, rk.x_sc_va);
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{
                    .ka_off = 0,
                    .kind = if (rk.w.quant_mode == .trellismx) .kv_quant_i8_row_x else .kv_quant_x,
                    .owner = @intCast(owner),
                    .ratio = ratio,
                });
            }
            try self.submitMat(rk, idxr.wk.?, main_dst_va, rk.x_i8_va, rk.x_sc_va, new_rows, idx_dst_va);
            if (can_record_patch) {
                switch (idxr.wk.?) {
                    // FITQ2 dense runs uncaptured until it has its own patch kinds (HANDOFF 18:45Z, item c).
                    .fitq2 => return error.Fitq2GraphPatchUnsupported, // graphs are off while dense_fitq2 is set
                    .hi2v6 => try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_idx_wk_out, .owner = @intCast(owner), .ratio = ratio }),
                    .i8_blk => try recordPatch(patches_out, active_graph, .{
                        .ka_off = 0,
                        .kind = if (new_rows <= 8) .kv_i8_blk_wk_out else .kv_i8_blk_pf_wk_out,
                        .owner = @intCast(owner),
                        .ratio = ratio,
                    }),
                    .mxfp4 => try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_mxfp4_wk, .owner = @intCast(owner), .ratio = ratio }),
                    .mxfp8 => try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_mxfp8_wk, .owner = @intCast(owner), .ratio = ratio }),
                    .f16_or_bf16 => try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_dense_wk, .owner = @intCast(owner), .ratio = ratio }),
                }
            }
            try self.sub(rk, rk.k.rmsnorm, .{ new_rows, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                .x_va = idx_dst_va,
                .w_va = idxr.k_norm_va,
                .out_va = idx_dst_va,
                .m_tokens = new_rows,
                .hidden = idx_dim,
                .in_stride = idx_dim,
                .out_stride = idx_dim,
                .w_is_bf16 = @intFromBool(idxr.k_norm_is_bf16),
                .in_is_f32 = 0,
                .out_is_f32 = 0,
                .eps = eps,
            });
            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rmsnorm, .owner = @intCast(owner | 0x80), .ratio = ratio });
            try self.sub(rk, rk.k.rope_partial, .{ 1, new_rows, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = idx_dst_va,
                .m_tokens = new_rows,
                .n_heads = 1,
                .head_dim = idx_dim,
                .rope_dim = mc.qk_rope_head_dim,
                .start_pos = row_start * ratio,
                .pos_stride = ratio,
                .inverse = 0,
                .compressed = 1,
                .orig_max_pos = mc.rope_compress_orig_max_pos,
                .theta = mc.compress_rope_theta,
                .factor = mc.rope_compress_factor,
                .beta_fast = mc.rope_compress_beta_fast,
                .beta_slow = mc.rope_compress_beta_slow,
                .pad0 = 0,
            });
            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rope_idx, .owner = @intCast(owner), .ratio = ratio });
            if (mtl != null and mtl.?.idx_k_quant_i8 != null and rkv.index_k_i8_vas[owner] != 0 and idx_dim <= 128) {
                try self.sub(rk, mtl.?.idx_k_quant_i8.?, .{ new_rows, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Int8QuantizeArgs{
                    .src_f16_va = idx_dst_va,
                    .dst_i8_va = rkv.index_k_i8_vas[owner] + @as(u64, row_start) * idx_dim,
                    .dst_sc_va = rkv.index_k_sc_vas[owner] + @as(u64, row_start) * 2,
                    .n_rows = new_rows,
                    .dim = idx_dim,
                    .group_size = idx_dim,
                    .pad0 = 0,
                });
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_idx_quant_i8, .owner = @intCast(owner), .ratio = ratio });
            }

            try self.sub(rk, rk.k.rope_partial, .{ 1, new_rows, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                .x_va = main_dst_va,
                .m_tokens = new_rows,
                .n_heads = 1,
                .head_dim = head_dim,
                .rope_dim = mc.qk_rope_head_dim,
                .start_pos = row_start * ratio,
                .pos_stride = ratio,
                .inverse = 0,
                .compressed = 1,
                .orig_max_pos = mc.rope_compress_orig_max_pos,
                .theta = mc.compress_rope_theta,
                .factor = mc.rope_compress_factor,
                .beta_fast = mc.rope_compress_beta_fast,
                .beta_slow = mc.rope_compress_beta_slow,
                .pad0 = 0,
            });
            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_rope_main, .owner = @intCast(owner), .ratio = ratio });
            if (!self.is_metal and rk.use_i8_idx and rkv.index_k_i8_vas[owner] != 0 and rk.k.indexer_quant_i8 != null) {
                try self.sub(rk, rk.k.indexer_quant_i8.?, .{ (new_rows + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerQuantI8Args{
                    .src_f16_va = idx_dst_va,
                    .dst_i8_va = rkv.index_k_i8_vas[owner] + @as(u64, row_start) * idx_dim,
                    .dst_sc_va = rkv.index_k_sc_vas[owner] + @as(u64, row_start) * 4,
                    .n_rows = new_rows,
                    .head_dim = idx_dim,
                    .src_stride = idx_dim,
                    .pad0 = 0,
                });
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_quant_k_i8, .owner = @intCast(owner), .ratio = ratio });
            }
            if (rkv.main_kv_is_rkv) {
                const use_rkv_8b_vec = (rkv.kv_mode == .hi2_8b and rk.k.kv_quant_rkv_8b != null and
                    head_dim == 512 and mc.qk_rope_head_dim == 64 and rkv.main_kv_row_bytes == 608 and
                    ((main_dst_va | rkv.main_kv_vas[owner] | rkv.main_kv_sink_vas[owner]) & 7) == 0);
                const rkv_k = switch (rkv.kv_mode) {
                    .fp8_e4m3 => rk.k.kv_quant_fp8_e4m3,
                    .fp8_e5m2 => rk.k.kv_quant_fp8_e5m2,
                    else => if (use_rkv_8b_vec) rk.k.kv_quant_rkv_8b else rk.k.kv_quant_rkv,
                } orelse return error.MissingRkvKernel;
                const grid_y: u32 = if (kv_pager.isFp8Kv(rkv.kv_mode) or use_rkv_8b_vec) 1 else ((head_dim + 31) / 32 + 7) / 8;
                const blk_x: u32 = if (use_rkv_8b_vec) 128 else 256;
                try self.sub(rk, rkv_k, .{ new_rows, grid_y, 1 }, .{ blk_x, 1, 1 }, abi.Hix2Ds41KvQuantRkvArgs{
                    .src_f16_va = main_dst_va,
                    .dst_rkv_va = rkv.main_kv_vas[owner] + @as(u64, row_start) * rkv.main_kv_row_bytes,
                    .sink_f16_va = rkv.main_kv_sink_vas[owner],
                    .n_rows = new_rows,
                    .head_dim = head_dim,
                    .rope_dim = mc.qk_rope_head_dim,
                    .src_stride = head_dim,
                    .row_start = row_start,
                    .kv_mode = @backingInt(rkv.kv_mode),
                    .row_bytes = rkv.main_kv_row_bytes,
                    .pad0 = 0,
                });
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_quant_rkv_dst, .owner = @intCast(owner), .ratio = ratio });
            } else if (rkv.main_kv_is_i8 and rk.k.kv_quant_i8_g32 != null) {
                try self.sub(rk, rk.k.kv_quant_i8_g32.?, .{ new_rows, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41KvQuantI8G32Args{
                    .src_f16_va = main_dst_va,
                    .dst_i8_va = rkv.main_kv_vas[owner] + @as(u64, row_start) * rkv.main_kv_row_bytes,
                    .n_rows = new_rows,
                    .head_dim = head_dim,
                    .src_stride = head_dim,
                    .pad0 = 0,
                });
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_quant_i8_dst, .owner = @intCast(owner), .ratio = ratio });
            }
            if (mtl != null and mtl.?.kv_quant_i8_g32 != null and rkv.main_kv_i8_vas[owner] != 0 and (head_dim & 31) == 0) {
                try self.sub(rk, mtl.?.kv_quant_i8_g32.?, .{ new_rows, 1, 1 }, .{ 512, 1, 1 }, abi.Hix2Ds41Int8QuantizeArgs{
                    .src_f16_va = main_dst_va,
                    .dst_i8_va = rkv.main_kv_i8_vas[owner] + @as(u64, row_start) * head_dim,
                    .dst_sc_va = rkv.main_kv_sc_vas[owner] + @as(u64, row_start) * (head_dim / 32) * 2,
                    .n_rows = new_rows,
                    .dim = head_dim,
                    .group_size = 32,
                    .pad0 = 0,
                });
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .kv_main_quant_i8, .owner = @intCast(owner), .ratio = ratio });
            }
        }
    }

    /// Rate-limited (100 ms) KFD eviction-delta poll used to freeze dynamic
    /// FITQ2 LoanCache/KvLoan promotions immediately if any eviction occurs.
    fn pollFitq2EvDelta(self: *Runner) u64 {
        const now = util.common.nowNs();
        if (self.fitq2_ev_baseline_set and (now - self.fitq2_ev_last_poll_ns) < 100 * std.time.ns_per_ms) {
            return self.fitq2_ev_delta_last;
        }
        self.fitq2_ev_last_poll_ns = now;
        const cur = ebpf_monitor.readKfdEvictedMs();
        if (!self.fitq2_ev_baseline_set) {
            self.fitq2_ev_baseline_ms = cur;
            self.fitq2_ev_baseline_set = true;
            self.fitq2_ev_delta_last = 0;
            return 0;
        }
        const delta = cur -| self.fitq2_ev_baseline_ms;
        self.fitq2_ev_delta_last = delta;
        if (delta != 0 and !self.fitq2_ev_freeze_logged) {
            self.fitq2_ev_freeze_logged = true;
            std.debug.print("[fitq2-ev-freeze] kfd_evicted_ms_delta={d} freezing dynamic LoanCache/KvLoan promotions\n", .{delta});
        }
        return delta;
    }

    fn submitIndexerScoreAndTopk(
        self: *const Runner,
        rk: *const RankState,
        rkv: *const RankKvState,
        lay: *const weights_mod.LayerWeights,
        li: usize,
        m_loc: u32,
        slice_start_pos: u32,
        m_start_global: u32,
        q_idx_base: u64,
        out_sel_base: u64,
        cand_mask_stride: u32,
        narrow_index: bool,
        use_i8_idx_now: bool,
        can_record_patch: bool,
        patches_out: ?*std.ArrayList(DecodePatch),
        active_graph: *const ?aql_graph.AqlGraph,
        bypass_indexer: bool,
    ) !void {
        const mc = &self.ranks[0].w.mc;
        const idx_heads = mc.indexer_n_heads;
        const idx_dim = mc.indexer_head_dim;
        const idx_topk = mc.indexer_budget;
        const idx_w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(idx_heads * idx_dim)));
        const mtl = rk.k.metal;
        const ratio = lay.compress_ratio;
        const kv_owner = lay.kv_source_slot.?;
        const max_c_rows: u32 = (slice_start_pos + m_loc) / ratio;
        const use_cand: u32 = if (mc.candidate_source_layer_id >= 0 and li > @as(usize, @intCast(mc.candidate_source_layer_id))) 1 else 0;
        const is_cand_src: bool = (mc.candidate_source_layer_id >= 0 and li == @as(usize, @intCast(mc.candidate_source_layer_id)));

        const use_radix_topk = (!self.is_metal and rk.k.indexer_topk_radix != null);
        const use_compact_cand = use_radix_topk and (use_cand != 0) and (rk.cand_idx_cap > 0);
        if (rkv.index_scratch_rows != 0 and (!use_i8_idx_now or can_record_patch)) return error.InvalidArgs;
        const use_compact_score = use_i8_idx_now and use_compact_cand and (rk.k.indexer_score_i8_compact != null);
        // The radix selector addresses its output mask using score_stride.
        // Keep the true causal length separate from the padded row pitch.
        const dense_stride = if (self.fitq2_group_index and m_loc > 1) cand_mask_stride else max_c_rows;
        const score_stride_now: u32 = if (use_compact_score) rk.cand_idx_cap else dense_stride;
        const sub_cap: u32 = if (use_compact_score)
            deriveDynamicIdxSubChunk(rk.scores_cap_floats, rk.cand_idx_cap, m_loc, 1)
        else if (can_record_patch)
            rk.idx_sub_chunk
        else
            deriveDynamicIdxSubChunk(rk.scores_cap_floats, dense_stride, m_loc, 64);

        var idx_m0: u32 = 0;
        while (idx_m0 < m_loc) : (idx_m0 += sub_cap) {
            const sub_m: u32 = @min(sub_cap, m_loc - idx_m0);
            const global_m0: u32 = m_start_global + idx_m0;
            const sub_q_va = q_idx_base + @as(u64, idx_m0) * idx_heads * idx_dim * 2;
            const sub_w_va = rk.w_idx_va + @as(u64, global_m0) * idx_heads * 2;
            const sub_cand_va: u64 = if (rk.cand_mask_va != 0) rk.cand_mask_va + @as(u64, global_m0) * cand_mask_stride else 0;
            if (rk.cand_mask_compact_only and use_cand != 0 and !use_compact_score) {
                return error.InvalidArgs;
            }
            const write_dense_cand = is_cand_src and !rk.cand_mask_compact_only and sub_cand_va != 0;
            const cand_row = if (self.tail_pass) |step| blk: {
                if (li < 20 or step.prefix) break :blk global_m0;
                if ((use_cand != 0 and !use_compact_score) or cand_mask_stride > 73728 or max_c_rows > 73728)
                    return error.InvalidArgs;
                break :blk try tailCandidateRow(step, rk.rank, global_m0, sub_m);
            } else global_m0;
            const sub_cand_idx_va: u64 = if (rk.cand_idx_cap > 0) rk.cand_idx_va + @as(u64, cand_row) * rk.cand_idx_cap * 4 else 0;
            const sub_cand_cnt_va: u64 = if (rk.cand_idx_cap > 0) rk.cand_cnt_va + @as(u64, cand_row) * 4 else 0;
            const sub_sel_va = out_sel_base + @as(u64, idx_m0) * idx_topk * 4;
            const sub_start_pos = slice_start_pos + idx_m0;

            if (bypass_indexer and use_radix_topk and use_cand == 0) {
                try self.sub(rk, rk.k.indexer_topk_radix.?, .{ sub_m, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerTopkRadixArgs{
                    .scores_va = rk.scores_va,
                    .out_indices_va = sub_sel_va,
                    .out_cand_va = if (write_dense_cand) sub_cand_va else 0,
                    .in_cand_idx_va = 0,
                    .in_cand_cnt_va = 0,
                    .out_cand_idx_va = if (is_cand_src) sub_cand_idx_va else 0,
                    .out_cand_cnt_va = if (is_cand_src) sub_cand_cnt_va else 0,
                    .m_tokens = sub_m,
                    .score_stride = max_c_rows,
                    .start_pos = sub_start_pos,
                    .ratio = ratio,
                    .fixed_kv_len = max_c_rows,
                    .topk = idx_topk,
                    .candidate_blocks = if (is_cand_src) mc.candidate_topk_blocks else 0,
                    .block_size = mc.candidate_block_size,
                    .in_cand_stride = 0,
                    .in_cand_len = 0,
                    .out_cand_stride = if (is_cand_src) rk.cand_idx_cap else 0,
                    .cand_mode = 0,
                });
                continue;
            }

            const max_cand_blocks: u32 = if (mc.candidate_block_size > 0) (max_c_rows + mc.candidate_block_size - 1) / mc.candidate_block_size else 0;
            const use_w6a_crows: bool = mtl != null and self.is_metal and self.ranks.len == 1 and
                m_loc <= 8 and sub_m == m_loc and
                idx_topk <= 2048 and
                mc.candidate_topk_blocks <= 2048 and
                mc.candidate_block_size > 0 and
                max_cand_blocks <= 65536 and
                rkv.cand_row_stride > 0 and
                rkv.cand_rows_va != 0 and rkv.cand_len_va != 0 and rkv.topk_ws_va != 0 and
                mtl.?.indexer_topk_p1 != null and mtl.?.indexer_topk_fin != null and
                mtl.?.idx_k_quant_i8 != null and
                mtl.?.indexer_score_i8_m1_nax != null and rkv.index_k_i8_vas[kv_owner] != 0 and
                idx_dim == 128 and idx_heads <= 32;

            if (use_w6a_crows and use_cand != 0) {
                const crs = rkv.cand_row_stride;
                try self.sub(rk, mtl.?.indexer_score_i8_m1_nax.?, .{ (crs + 31) / 32, sub_m, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerScoreI8CrowsArgs{
                    .q_idx_va = sub_q_va,
                    .weights_va = sub_w_va,
                    .k_idx_i8_va = rkv.index_k_i8_vas[kv_owner],
                    .k_idx_sc_va = rkv.index_k_sc_vas[kv_owner],
                    .cand_rows_va = rkv.cand_rows_va,
                    .cand_len_va = rkv.cand_len_va,
                    .cand_mask_va = 0,
                    .out_scores_va = rk.scores_va,
                    .m_tokens = sub_m,
                    .kv_len = max_c_rows,
                    .out_stride = crs,
                    .n_heads = idx_heads,
                    .head_dim = idx_dim,
                    .cand_row_stride = crs,
                    .start_pos = sub_start_pos,
                    .ratio = ratio,
                    .weight_scale = idx_w_scale,
                    .use_cand_mask = 0,
                });
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_score_i8_crows, .ratio = ratio, .m_tokens = sub_m });
                try self.sub(rk, mtl.?.indexer_topk_fin.?, .{ 1, sub_m, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerTopkMultiArgs{
                    .scores_va = rk.scores_va,
                    .out_indices_va = sub_sel_va,
                    .out_cand_va = 0,
                    .out_cand_rows_va = rkv.cand_rows_va,
                    .out_cand_len_va = rkv.cand_len_va,
                    .scratch_va = rkv.topk_ws_va,
                    .m_tokens = sub_m,
                    .score_stride = crs,
                    .start_pos = sub_start_pos,
                    .ratio = ratio,
                    .fixed_kv_len = max_c_rows,
                    .topk = idx_topk,
                    .candidate_blocks = 0,
                    .block_size = mc.candidate_block_size,
                    .cand_row_stride = crs,
                    .n_tg = 0,
                });
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_topk_multi, .row_delta = 1, .ratio = ratio, .m_tokens = sub_m });
            } else {
                if (use_compact_score) {
                    const compact_args = abi.Hix2Ds41IndexerScoreI8CompactArgs{
                        .q_i8_va = rk.q_idx_i8_va + @as(u64, idx_m0) * idx_heads * idx_dim,
                        .q_sc_va = rk.q_idx_sc_va + @as(u64, idx_m0) * idx_heads * 4,
                        .weights_va = sub_w_va,
                        .k_i8_va = rkv.index_k_i8_vas[kv_owner],
                        .k_sc_va = rkv.index_k_sc_vas[kv_owner],
                        .in_cand_idx_va = sub_cand_idx_va,
                        .in_cand_cnt_va = sub_cand_cnt_va,
                        .out_scores_va = rk.scores_va,
                        .m_tokens = sub_m,
                        .kv_len = max_c_rows,
                        .in_cand_stride = rk.cand_idx_cap,
                        .n_heads = idx_heads,
                        .head_dim = idx_dim,
                        .start_pos = sub_start_pos,
                        .ratio = ratio,
                        .weight_scale = idx_w_scale,
                    };
                    try self.sub(rk, rk.k.indexer_score_i8_compact.?, .{ (rk.cand_idx_cap + 127) / 128, sub_m, 1 }, .{ 256, 1, 1 }, compact_args);
                    if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_score_i8_compact, .ratio = ratio, .m_tokens = sub_m });
                } else if (!self.is_metal and use_i8_idx_now) {
                    const idx_i8_args = abi.Hix2Ds41IndexerScoreI8Args{
                        .q_i8_va = rk.q_idx_i8_va + @as(u64, idx_m0) * idx_heads * idx_dim,
                        .q_sc_va = rk.q_idx_sc_va + @as(u64, idx_m0) * idx_heads * 4,
                        .weights_va = sub_w_va,
                        .k_i8_va = rkv.index_k_i8_vas[kv_owner],
                        .k_sc_va = rkv.index_k_sc_vas[kv_owner],
                        .cand_mask_va = if (use_cand != 0) sub_cand_va else 0,
                        .out_scores_va = rk.scores_va,
                        .m_tokens = sub_m,
                        .kv_len = max_c_rows,
                        .max_kv_stride = dense_stride,
                        .n_heads = idx_heads,
                        .head_dim = idx_dim,
                        .use_cand_mask = use_cand,
                        .start_pos = sub_start_pos,
                        .ratio = ratio,
                        .weight_scale = idx_w_scale,
                        .pad0 = 0,
                    };
                    const narrow = self.i8_idx_mode != .off and rk.k.indexer_score_i8_narrow != null and
                        rk.w.quant_mode == .fitq2 and self.device.gfxTarget(rk.dev_idx) == hal.parseGfxTarget("gfx1030") and
                        sub_m == m_loc and max_c_rows >= 16384 and
                        useNarrowIndex(self.ranks.len, sub_m, idx_heads, idx_dim, idx_topk, use_cand != 0, can_record_patch);
                    if (narrow_index) {
                        if (can_record_patch or use_cand != 0 or dense_stride != max_c_rows or sub_m != m_loc or idx_heads != 32 or idx_dim != 128) return error.InvalidArgs;
                        const kernel = rk.k.indexer_score_i8_narrow orelse return error.InvalidArgs;
                        try self.sub(rk, kernel, .{ (max_c_rows + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, idx_i8_args);
                    } else if (narrow and dense_stride == max_c_rows and util.env.fitq2_preset.active == .off) {
                        try self.sub(rk, rk.k.indexer_score_i8_narrow.?, .{ (max_c_rows + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, idx_i8_args);
                    } else if (rk.k.indexer_score_i8_bm64 != null) {
                        try self.sub(rk, rk.k.indexer_score_i8_bm64.?, .{ (max_c_rows + 127) / 128, (sub_m + 63) / 64, 1 }, .{ 256, 1, 1 }, idx_i8_args);
                        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_score_i8, .ratio = ratio, .m_tokens = sub_m });
                    } else {
                        try self.sub(rk, rk.k.indexer_score_i8_bm32_bn64_h4.?, .{ (max_c_rows + 63) / 64, (sub_m + 31) / 32, 1 }, .{ 256, 1, 1 }, idx_i8_args);
                        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_score_i8_bn64, .ratio = ratio, .m_tokens = sub_m });
                    }
                } else {
                    const idx_args = abi.Hix2Ds41IndexerScoreArgs{
                        .q_idx_va = sub_q_va,
                        .weights_va = sub_w_va,
                        .k_idx_va = rkv.index_k_vas[kv_owner],
                        .cand_mask_va = if (use_cand != 0) sub_cand_va else 0,
                        .out_scores_va = rk.scores_va,
                        .m_tokens = sub_m,
                        .kv_len = max_c_rows,
                        .max_kv_stride = max_c_rows,
                        .n_heads = idx_heads,
                        .head_dim = idx_dim,
                        .use_cand_mask = use_cand,
                        .start_pos = sub_start_pos,
                        .ratio = ratio,
                        .weight_scale = idx_w_scale,
                        .pad0 = 0,
                    };
                    if (mtl != null and idx_dim == 128 and sub_m >= 2) {
                        try self.sub(rk, mtl.?.indexer_score_nax, .{ (max_c_rows + 31) / 32, (sub_m + 31) / 32, 1 }, .{ 256, 1, 1 }, idx_args);
                        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_score_nax, .ratio = ratio, .m_tokens = sub_m });
                    } else if (mtl != null and idx_dim == 128 and idx_heads <= 32 and mtl.?.indexer_score_m1_nax != null) {
                        try self.sub(rk, mtl.?.indexer_score_m1_nax.?, .{ (max_c_rows + 31) / 32, sub_m, 1 }, .{ 256, 1, 1 }, idx_args);
                        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_score_nax, .ratio = ratio, .m_tokens = sub_m });
                    } else {
                        const use_b8 = (!self.is_metal and idx_heads <= 32 and idx_dim == 128);
                        const use_bm32 = use_b8 and sub_m >= 8 and (rk.k.indexer_score_bm32 != null);
                        const idx_kern = if (use_bm32) rk.k.indexer_score_bm32.? else if (use_b8) rk.k.indexer_score_b8 else rk.k.indexer_score;
                        const idx_gx: u32 = if (use_b8) (max_c_rows + 7) / 8 else max_c_rows;
                        const idx_gy: u32 = if (use_bm32) (sub_m + 31) / 32 else sub_m;
                        const idx_bx: u32 = if (use_b8) 256 else 32;
                        try self.sub(rk, idx_kern, .{ idx_gx, idx_gy, 1 }, .{ idx_bx, 1, 1 }, idx_args);
                        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_score, .ratio = ratio, .m_tokens = sub_m });
                    }
                }

                if (use_w6a_crows and is_cand_src) {
                    const tk_m = abi.Hix2Ds41IndexerTopkMultiArgs{
                        .scores_va = rk.scores_va,
                        .out_indices_va = sub_sel_va,
                        .out_cand_va = sub_cand_va,
                        .out_cand_rows_va = rkv.cand_rows_va,
                        .out_cand_len_va = rkv.cand_len_va,
                        .scratch_va = rkv.topk_ws_va,
                        .m_tokens = sub_m,
                        .score_stride = max_c_rows,
                        .start_pos = sub_start_pos,
                        .ratio = ratio,
                        .fixed_kv_len = max_c_rows,
                        .topk = idx_topk,
                        .candidate_blocks = mc.candidate_topk_blocks,
                        .block_size = mc.candidate_block_size,
                        .cand_row_stride = rkv.cand_row_stride,
                        .n_tg = 16,
                    };
                    try self.sub(rk, mtl.?.indexer_topk_p1.?, .{ 16, sub_m, 1 }, .{ 256, 1, 1 }, tk_m);
                    if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_topk_multi, .row_delta = 0, .ratio = ratio, .m_tokens = sub_m });
                    try self.sub(rk, mtl.?.indexer_topk_fin.?, .{ 1, sub_m, 1 }, .{ 256, 1, 1 }, tk_m);
                    if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_topk_multi, .row_delta = 0, .ratio = ratio, .m_tokens = sub_m });
                } else if (use_radix_topk) {
                    try self.sub(rk, rk.k.indexer_topk_radix.?, .{ sub_m, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerTopkRadixArgs{
                        .scores_va = rk.scores_va,
                        .out_indices_va = sub_sel_va,
                        .out_cand_va = if (write_dense_cand) sub_cand_va else 0,
                        .in_cand_idx_va = if (use_compact_cand) sub_cand_idx_va else 0,
                        .in_cand_cnt_va = if (use_compact_cand) sub_cand_cnt_va else 0,
                        .out_cand_idx_va = if (is_cand_src) sub_cand_idx_va else 0,
                        .out_cand_cnt_va = if (is_cand_src) sub_cand_cnt_va else 0,
                        .m_tokens = sub_m,
                        .score_stride = score_stride_now,
                        .start_pos = sub_start_pos,
                        .ratio = ratio,
                        .fixed_kv_len = max_c_rows,
                        .topk = idx_topk,
                        .candidate_blocks = if (is_cand_src) mc.candidate_topk_blocks else 0,
                        .block_size = mc.candidate_block_size,
                        .in_cand_stride = if (use_compact_cand) rk.cand_idx_cap else 0,
                        .in_cand_len = 0,
                        .out_cand_stride = if (is_cand_src) rk.cand_idx_cap else 0,
                        .cand_mode = if (use_compact_score) 2 else if (use_compact_cand) 1 else 0,
                    });
                    if (can_record_patch) try recordPatch(patches_out, active_graph, .{
                        .ka_off = 0,
                        .kind = if (use_compact_score) .idx_topk_radix_compact else .idx_topk_radix,
                        .ratio = ratio,
                        .m_tokens = sub_m,
                    });
                } else {
                    try self.sub(rk, rk.k.indexer_topk, .{ sub_m, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerTopkArgs{
                        .scores_va = rk.scores_va,
                        .out_indices_va = sub_sel_va,
                        .out_cand_va = if (write_dense_cand) sub_cand_va else 0,
                        .m_tokens = sub_m,
                        .score_stride = max_c_rows,
                        .start_pos = sub_start_pos,
                        .ratio = ratio,
                        .fixed_kv_len = max_c_rows,
                        .topk = idx_topk,
                        .candidate_blocks = if (is_cand_src) mc.candidate_topk_blocks else 0,
                        .block_size = mc.candidate_block_size,
                    });
                    if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .idx_topk, .ratio = ratio, .m_tokens = sub_m });
                }
            }
        }
    }

    fn maybeInvokeSpotlight(
        self: *const Runner,
        rk: *const RankState,
        ri: usize,
        li: usize,
        chunk_pos: u32,
        chunk_m: u32,
        q_va: u64,
        window_va: u64,
        recent_kv_va: u64,
        main_kv_va: u64,
        selected_va: u64,
        res_va: u64,
        sink_va: u64,
        n_heads_loc: u32,
        head_dim: u32,
        rope_dim: u32,
        window_cap: u32,
        ratio: u32,
        selected_k: u32,
        n_rows: u32,
        n_slots: u32,
        main_kv_is_i8: bool,
    ) !void {
        const sp = self.spotlight orelse return;
        if (chunk_m == 0) return;
        const chunk_end = chunk_pos + chunk_m;
        const ov_start = @max(chunk_pos, sp.query_start);
        const ov_end = @min(chunk_end, sp.query_end);
        if (ov_end <= ov_start) return;
        const p_off: u64 = ov_start - chunk_pos;
        const p_m: u32 = ov_end - ov_start;
        try sp.onMla(sp.ctx, rk.q, .{
            .rank = ri,
            .layer_idx = li,
            .q_va = q_va + p_off * n_heads_loc * head_dim * 2,
            .window_va = window_va,
            .recent_kv_va = recent_kv_va,
            .recent_pos_start = chunk_pos,
            .main_kv_va = main_kv_va,
            .selected_va = if (selected_va != 0) selected_va + p_off * selected_k * 4 else 0,
            .res_va = res_va,
            .sink_va = sink_va,
            .n_heads_loc = n_heads_loc,
            .head_dim = head_dim,
            .rope_dim = rope_dim,
            .window_cap = window_cap,
            .ratio = ratio,
            .selected_k = selected_k,
            .selected_stride = selected_k,
            .n_rows = n_rows,
            .n_slots = n_slots,
            .main_kv_is_i8 = main_kv_is_i8,
            .q_m = p_m,
            .q_pos_start = ov_start,
        });
    }

    // Reuse the allocated split-K workspace. A row consumes split_k
    // consecutive partials per head. Score and reduce exactly as for C1.
    const JointMlaRange = struct {
        used: u64 = 0,

        fn take(self: *@This(), capacity: u64, width: u32, split: u32) ?u64 {
            if (width < 2 or width > 6 or split <= 1) return null;
            const need = @as(u64, width) * split;
            if (need > capacity -| self.used) return null;
            const first = self.used;
            self.used += need;
            return first;
        }
    };

    test "deepseek41 FITQ2 joint MLA partial offsets and exact capacity" {
        var range: JointMlaRange = .{};
        for ([_]u32{ 2, 3, 4, 6 }, 0..) |width, i| {
            const split = selectMlaSplitK(72, 16, width, 512, 36);
            try std.testing.expectEqual(@as(u64, i * 72), range.take(288, width, split).?);
        }
        try std.testing.expect(range.take(288, 2, 2) == null);
        try std.testing.expectEqual(@as(u64, 288), range.used);
        for ([_]u32{ 0, 1, 7, 24 }) |width| try std.testing.expect(range.take(4096, width, 2) == null);
        try std.testing.expect(range.take(4096, 2, 1) == null);
    }

    fn issueMla(self: *Runner, rk: *RankState, kernel: hal.KernelDesc, grid: [3]u32, threads: u32, args: anytype, ordered: bool) !void {
        try self.device.submitKernelEx(rk.q, kernel, grid, .{ threads, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .barrier = ordered, .flush_doorbell = false });
    }

    fn mlaSnapshot(self: *Runner, rk: *RankState, ri: usize, bs: []const BatchSlotRef, wins: []const abi.Hix2Ds41KvWindowStoreArgs, mem: []u8, output_len: usize, restore: bool) !void {
        const out = rk.scratch_arena.buf;
        if (rk.o_va < out.va or rk.o_va - out.va + output_len > out.size) return error.InvalidArgs;
        const offset = rk.o_va - out.va;
        if (restore) try self.device.copyH2D(out, offset, mem[0..output_len]) else try self.device.copyD2H(mem[0..output_len], out, offset);
        var cursor = output_len;
        var i: usize = 0;
        for (bs) |ref| {
            if (ref.verify_rows == 0) continue;
            const w = wins[i];
            const buf = ref.kv.ranks[ri].arena.buf;
            const size = @as(usize, w.window_cap) * w.hidden * 2;
            if (w.window_va < buf.va or w.window_va - buf.va + size > buf.size or cursor + size > mem.len) return error.InvalidArgs;
            const slice = mem[cursor..][0..size];
            const start = w.window_va - buf.va;
            if (restore) try self.device.copyH2D(buf, start, slice) else try self.device.copyD2H(slice, buf, start);
            cursor += size;
            i += 1;
        }
        if (i != wins.len or cursor != mem.len) return error.InvalidArgs;
    }

    fn tryJointMla(self: *Runner, rk: *RankState, ri: usize, li: usize, bs: []const BatchSlotRef) !bool {
        if (!self.fitq2_joint_mla or self.ranks.len != 4 or rk.w.quant_mode != .fitq2 or
            self.is_metal or self.device.gfxTarget(rk.dev_idx) != hal.parseGfxTarget("gfx1030") or
            bs.len < 4 or bs.len > 24 or bs[0].verify_rows < 2) return false;
        const first_rkv = &bs[0].kv.ranks[ri];
        const is_rkv = first_rkv.main_kv_is_rkv;
        const rkv_mode = first_rkv.kv_mode;
        const i8_main = !is_rkv and first_rkv.main_kv_is_i8;
        if (i8_main and (rk.k.kv_quant_i8_g32 == null or rk.k.sparse_mla_mqa8_splitk_i8 == null))
            return error.MissingFitq2Kernels;
        const rkv_mla_k: ?hal.KernelDesc = if (is_rkv) switch (rkv_mode) {
            .hi2_8b => if (self.ranks[0].w.mc.head_dim == 512 and self.ranks[0].w.mc.qk_rope_head_dim == 64) rk.k.sparse_mla_rkv_8b else rk.k.sparse_mla_rkv_8b_gen,
            .hi2_6b => rk.k.sparse_mla_rkv_6b,
            .hi2_5b => rk.k.sparse_mla_rkv_5b,
            .hi2_4b => rk.k.sparse_mla_rkv_4b,
            .hi4_kv => rk.k.sparse_mla_rkv_hi4,
            .fp8_e4m3 => rk.k.sparse_mla_rkv_fp8_e4m3,
            .fp8_e5m2 => rk.k.sparse_mla_rkv_fp8_e5m2,
            else => null,
        } else null;
        if (is_rkv and rkv_mla_k == null) return false;
        const mqa_k: hal.KernelDesc = if (is_rkv) rkv_mla_k.? else if (i8_main) rk.k.sparse_mla_mqa8_splitk_i8.? else rk.k.sparse_mla_mqa8_splitk orelse return false;
        const reduce = rk.k.sparse_mla_splitk_reduce orelse return false;
        const mc = &self.ranks[0].w.mc;
        const head_dim = mc.head_dim;
        const idx_topk = mc.indexer_budget;
        const n_heads_loc = rk.w.tp_plan.n_heads_local;
        if (head_dim != 512 or n_heads_loc != 16 or idx_topk != 512) return false;
        const mla_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const lay = &rk.w.layers[li];
        const ratio = lay.compress_ratio;
        const compressed: u32 = if (ratio != 0) 1 else 0;
        const rope_theta: f32 = if (ratio != 0) mc.compress_rope_theta else mc.rope_theta;
        const orig_pos: u32 = if (ratio != 0) mc.rope_compress_orig_max_pos else 0;
        const kv_owner_opt = lay.kv_source_slot;
        const capacity = @as(u64, rk.mla_max_split_k) * @max(@as(usize, 8), mtp_mod.MAX_DRAFT_BLOCK + 1);
        var range: JointMlaRange = .{};
        var args: [4]abi.Hix2Ds41SparseMlaMqaArgs = undefined;
        var rkv_args: [4]abi.Hix2Ds41SparseMlaRkvArgs = undefined;
        var wins: [4]abi.Hix2Ds41KvWindowStoreArgs = undefined;
        var ropes: [4]abi.Hix2Ds41RopeArgs = undefined;
        var count: usize = 0;
        var offset_row: usize = 0;
        // validateJointBatch already guarantees contiguous rows, distinct KV
        // states and slot bounds. Do not enqueue anything until all slots fit.
        for (bs, 0..) |ref, si| {
            if (ref.verify_rows == 0) continue;
            if (count == args.len or si != offset_row) return false;
            const slot_m = ref.verify_rows;
            const slot_pos = ref.start_pos;
            const slot_kv = ref.kv;
            const rkv = &slot_kv.ranks[ri];
            if (rkv.kv_stream != null or rkv.main_kv_is_rkv != is_rkv or (is_rkv and rkv.kv_mode != rkv_mode) or rkv.main_kv_is_i8 != i8_main or slot_m > slot_kv.window_cap) return false;
            const eff_split_k = selectMlaSplitK(rk.live_cus, n_heads_loc, slot_m, idx_topk, rk.mla_max_split_k);
            const offset = (range.take(capacity, slot_m, eff_split_k) orelse return false) * n_heads_loc;
            const slot_q_va = rk.q_va + si * n_heads_loc * head_dim * 2;
            const slot_kv_va = rk.kv_va + si * head_dim * 2;
            const slot_o_va = rk.o_va + si * n_heads_loc * head_dim * 2;
            const win_layer_va = rkv.window_va + li * slot_kv.window_cap * head_dim * 2;
            const sel_base_va: u64 = if (lay.index_source_slot) |io_slot| rk.selected_slots[io_slot] + si * idx_topk * 4 else 0;
            const main_va = if (kv_owner_opt) |ko| rkv.main_kv_vas[ko] else 0;
            const part_o_va = rk.mla_part_o_va + offset * head_dim * 4;
            const part_lse_va = rk.mla_part_lse_va + offset * 8;
            args[count] = abi.Hix2Ds41SparseMlaMqaArgs{
                .q_va = slot_q_va,
                .window_va = win_layer_va,
                .recent_kv_va = slot_kv_va,
                .main_kv_va = main_va,
                .selected_va = sel_base_va,
                .sink_va = lay.attn_sink_va,
                .out_va = slot_o_va,
                .partial_o_va = part_o_va,
                .partial_lse_va = part_lse_va,
                .m_tokens = slot_m,
                .start_pos = slot_pos,
                .n_heads = n_heads_loc,
                .head_dim = head_dim,
                .window_cap = slot_kv.window_cap,
                .ratio = ratio,
                .selected_k = idx_topk,
                .selected_stride = idx_topk,
                .prefill_kv_len = slot_m,
                .split_k = eff_split_k,
                .scale = mla_scale,
                .pad0 = if (i8_main) abi.HIX2_DS41_MLA_FLAG_MAIN_KV_I8 else 0,
            };
            if (is_rkv) {
                rkv_args[count] = abi.Hix2Ds41SparseMlaRkvArgs{
                    .q_va = slot_q_va,
                    .window_va = win_layer_va,
                    .recent_kv_va = slot_kv_va,
                    .main_kv_va = main_va,
                    .sink_kv_va = if (kv_owner_opt) |ko| rkv.main_kv_sink_vas[ko] else 0,
                    .selected_va = sel_base_va,
                    .sink_va = lay.attn_sink_va,
                    .out_va = slot_o_va,
                    .partial_o_va = part_o_va,
                    .partial_lse_va = part_lse_va,
                    .m_tokens = slot_m,
                    .start_pos = slot_pos,
                    .n_heads = n_heads_loc,
                    .head_dim = head_dim,
                    .rope_dim = mc.qk_rope_head_dim,
                    .window_cap = slot_kv.window_cap,
                    .ratio = ratio,
                    .selected_k = idx_topk,
                    .selected_stride = idx_topk,
                    .prefill_kv_len = slot_m,
                    .split_k = eff_split_k,
                    .scale = mla_scale,
                    .kv_mode = @backingInt(rkv.kv_mode),
                    .row_bytes = rkv.main_kv_row_bytes,
                    .sink_rows = @intCast(RKV_SINK_ROWS),
                    .pad0 = 0,
                };
            }
            wins[count] = abi.Hix2Ds41KvWindowStoreArgs{
                .kv_va = slot_kv_va,
                .window_va = win_layer_va,
                .m_tokens = slot_m,
                .start_pos = slot_pos,
                .hidden = head_dim,
                .window_cap = slot_kv.window_cap,
            };
            ropes[count] = abi.Hix2Ds41RopeArgs{
                .x_va = slot_o_va,
                .m_tokens = slot_m,
                .n_heads = n_heads_loc,
                .head_dim = head_dim,
                .rope_dim = mc.qk_rope_head_dim,
                .start_pos = slot_pos,
                .pos_stride = 1,
                .inverse = 1,
                .compressed = compressed,
                .orig_max_pos = orig_pos,
                .theta = rope_theta,
                .factor = mc.rope_compress_factor,
                .beta_fast = mc.rope_compress_beta_fast,
                .beta_slow = mc.rope_compress_beta_slow,
                .pad0 = 0,
            };
            offset_row += slot_m;
            count += 1;
        }
        if (count < 2 or offset_row != bs.len) return false;
        // Check the first 40 layers per concurrency and rank when requested.
        // Compare the original attention, window stores and inverse RoPE
        // against the new schedule using exactly the same inputs.
        const check = self.joint_mla_check and self.joint_mla_checked[count - 2][ri] < 40;
        const output_len = bs.len * n_heads_loc * head_dim * 2;
        var total = output_len;
        for (wins[0..count]) |w| total += @as(usize, w.window_cap) * head_dim * 2;
        const storage = if (check) try self.allocator.alloc(u8, total * 2) else null;
        defer if (storage) |mem| self.allocator.free(mem);
        if (storage) |mem| {
            // Complete outstanding all-rank gathers before any rank-local waits.
            if (ri == 0) try self.syncAll() else try self.syncRank(rk);
            const baseline = mem[0..total];
            const temp = mem[total..];
            try self.mlaSnapshot(rk, ri, bs, wins[0..count], temp, output_len, false);
            var no_graph: ?aql_graph.AqlGraph = null;
            var which: usize = 0;
            for (bs, 0..) |ref, si| {
                if (ref.verify_rows == 0) continue;
                const a = args[which];
                try self.submitSparseMlaSlot(rk, ref.kv, ri, li, ref.verify_rows, ref.start_pos, a.q_va, a.recent_kv_va, a.out_va, si * idx_topk * 4, null, null, &no_graph);
                which += 1;
            }
            try self.syncRank(rk);
            try self.mlaSnapshot(rk, ri, bs, wins[0..count], baseline, output_len, false);
            // Restore the windows and complement the reference bytes so
            // a missing store cannot pass by reusing the reference output.
            for (temp[0..output_len], baseline[0..output_len]) |*dst, b| dst.* = ~b;
            try self.mlaSnapshot(rk, ri, bs, wins[0..count], temp, output_len, true);
        }
        // First packet of each phase waits for the entire preceding phase.
        // Within each phase the four slots have disjoint write ranges.
        if (is_rkv) {
            for (rkv_args[0..count], 0..) |a, i| try self.issueMla(rk, mqa_k, .{ (n_heads_loc + 7) / 8, a.m_tokens, a.split_k }, 256, a, i == 0);
        } else {
            for (args[0..count], 0..) |a, i| try self.issueMla(rk, mqa_k, .{ (n_heads_loc + 7) / 8, a.m_tokens, a.split_k }, 256, a, i == 0);
        }
        for (args[0..count], 0..) |a, i| try self.issueMla(rk, reduce, .{ n_heads_loc, a.m_tokens, 1 }, 256, a, i == 0);
        for (wins[0..count]) |w| try self.issueMla(rk, rk.k.kv_window_store, .{ w.m_tokens, (head_dim + 255) / 256, 1 }, 256, w, false);
        for (ropes[0..count], 0..) |r, i| try self.issueMla(rk, rk.k.rope_partial, .{ n_heads_loc, r.m_tokens, 1 }, 32, r, i == 0);
        if (storage) |mem| {
            try self.syncRank(rk);
            try self.mlaSnapshot(rk, ri, bs, wins[0..count], mem[total..], output_len, false);
            if (!std.mem.eql(u8, mem[0..total], mem[total..])) {
                std.debug.print("[fitq2-joint-mla-mismatch] rank={d} layer={d} rows={d}\n", .{ ri, li, bs.len });
                return error.InvalidArgs;
            }
            self.joint_mla_checked[count - 2][ri] += 1;
            std.debug.print("[fitq2-joint-mla-exact] rank={d} layer={d} slots={d} rows={d} outputs={d} windows={d}\n", .{ ri, li, count, bs.len, output_len, total - output_len });
        }
        self.joint_mla_calls +%= 1;
        if (ri == 0 and !self.joint_mla_logged) {
            std.debug.print("[fitq2-joint-mla] slots={d} rows={d} partials={d}/{d}\n", .{ count, bs.len, range.used, capacity });
            self.joint_mla_logged = true;
        }
        return true;
    }

    fn lastWindow(cap: u32, dim: u32, pos: u32, rows: u32, src: u64, dst: u64) abi.Hix2Ds41KvWindowStoreArgs {
        const n = @min(rows, cap);
        const skip = rows - n;
        return .{ .kv_va = src + @as(u64, skip) * dim * 2, .window_va = dst, .m_tokens = n, .start_pos = pos + skip, .hidden = dim, .window_cap = cap };
    }

    fn submitSparseMlaSlot(
        self: *Runner,
        rk: *RankState,
        slot_kv: *KvState,
        ri: usize,
        li: usize,
        slot_m: u32,
        slot_pos: u32,
        slot_q_va: u64,
        slot_kv_va: u64,
        slot_o_va: u64,
        slot_sel_off_bytes: u64,
        parity_graph: ?*DecodeParityGraph,
        patches_out: ?*std.ArrayList(DecodePatch),
        active_graph: *const ?aql_graph.AqlGraph,
    ) !void {
        const mc = &self.ranks[0].w.mc;
        const head_dim = mc.head_dim;
        const idx_topk = mc.indexer_budget;
        const mla_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const can_record_patch = (patches_out != null);
        const lay = &rk.w.layers[li];
        const rkv = &slot_kv.ranks[ri];
        const plan = rk.w.tp_plan;
        const n_heads_loc = plan.n_heads_local;
        const ratio = lay.compress_ratio;
        const compressed: u32 = if (ratio != 0) 1 else 0;
        const rope_theta: f32 = if (ratio != 0) mc.compress_rope_theta else mc.rope_theta;
        const orig_pos: u32 = if (ratio != 0) mc.rope_compress_orig_max_pos else 0;
        const mtl = rk.k.metal;
        const win_layer_va = rkv.window_va + li * slot_kv.window_cap * head_dim * 2;
        const kv_owner_opt = lay.kv_source_slot;
        const idx_owner_opt = lay.index_source_slot;
        const sel_base_va: u64 = if (idx_owner_opt) |io_slot| rk.selected_slots[io_slot] + slot_sel_off_bytes else 0;
        var did_ring_win_store: bool = false;
        var did_ring_spotlight: bool = false;

        if (rkv.main_kv_is_rkv and (self.is_metal or head_dim <= 512)) {
            const use_pf_sdot4 = (rkv.kv_mode == .hi2_8b and head_dim == 512 and mc.qk_rope_head_dim == 64 and slot_m > 8 and rk.k.sparse_mla_rkv_8b_pf_sdot4 != null);
            const rkv_mla_k = (switch (rkv.kv_mode) {
                .hi2_8b => if (head_dim == 512 and mc.qk_rope_head_dim == 64)
                    (if (use_pf_sdot4) rk.k.sparse_mla_rkv_8b_pf_sdot4 else rk.k.sparse_mla_rkv_8b)
                else
                    rk.k.sparse_mla_rkv_8b_gen,
                .hi2_6b => rk.k.sparse_mla_rkv_6b,
                .hi2_5b => rk.k.sparse_mla_rkv_5b,
                .hi2_4b => rk.k.sparse_mla_rkv_4b,
                .hi4_kv => rk.k.sparse_mla_rkv_hi4,
                .fp8_e4m3 => rk.k.sparse_mla_rkv_fp8_e4m3,
                .fp8_e5m2 => rk.k.sparse_mla_rkv_fp8_e5m2,
                else => null,
            }) orelse return error.MissingRkvKernel;
            const split_k: u32 = selectMlaSplitK(rk.live_cus, n_heads_loc, slot_m, idx_topk, rk.mla_max_split_k);
            const eff_split_k: u32 = if (self.fitq2_ordered_verify and rk.k.sparse_mla_splitk_reduce != null)
                selectMlaSplitK(rk.live_cus, n_heads_loc, 1, idx_topk, rk.mla_max_split_k)
            else if (slot_m <= 8 and rk.k.sparse_mla_splitk_reduce != null)
                split_k
            else
                1;
            const main_va_rkv = if (kv_owner_opt) |ko| rkv.main_kv_vas[ko] else 0;
            const sink_va_rkv = if (kv_owner_opt) |ko| rkv.main_kv_sink_vas[ko] else 0;
            const rkv_args = abi.Hix2Ds41SparseMlaRkvArgs{
                .q_va = slot_q_va,
                .window_va = win_layer_va,
                .recent_kv_va = slot_kv_va,
                .main_kv_va = main_va_rkv,
                .sink_kv_va = sink_va_rkv,
                .selected_va = sel_base_va,
                .sink_va = lay.attn_sink_va,
                .out_va = slot_o_va,
                .partial_o_va = rk.mla_part_o_va,
                .partial_lse_va = rk.mla_part_lse_va,
                .m_tokens = slot_m,
                .start_pos = slot_pos,
                .n_heads = n_heads_loc,
                .head_dim = head_dim,
                .rope_dim = mc.qk_rope_head_dim,
                .window_cap = slot_kv.window_cap,
                .ratio = ratio,
                .selected_k = idx_topk,
                .selected_stride = idx_topk,
                .prefill_kv_len = slot_m,
                .split_k = eff_split_k,
                .scale = mla_scale,
                .kv_mode = @backingInt(rkv.kv_mode),
                .row_bytes = rkv.main_kv_row_bytes,
                .sink_rows = @intCast(RKV_SINK_ROWS),
                .pad0 = 0,
            };
            const use_pf_fa2 = !self.is_metal and use_pf_sdot4;
            try self.sub(rk, rkv_mla_k, .{
                if (use_pf_fa2) (n_heads_loc + 15) / 16 else (n_heads_loc + 7) / 8,
                slot_m,
                eff_split_k,
            }, .{
                if (use_pf_fa2) 512 else 256,
                1,
                1,
            }, rkv_args);
            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .sparse_mla_rkv_pos });
            if (eff_split_k > 1) {
                const red_args = abi.Hix2Ds41SparseMlaMqaArgs{
                    .q_va = slot_q_va,
                    .window_va = win_layer_va,
                    .recent_kv_va = slot_kv_va,
                    .main_kv_va = main_va_rkv,
                    .selected_va = sel_base_va,
                    .sink_va = lay.attn_sink_va,
                    .out_va = slot_o_va,
                    .partial_o_va = rk.mla_part_o_va,
                    .partial_lse_va = rk.mla_part_lse_va,
                    .m_tokens = slot_m,
                    .start_pos = slot_pos,
                    .n_heads = n_heads_loc,
                    .head_dim = head_dim,
                    .window_cap = slot_kv.window_cap,
                    .ratio = ratio,
                    .selected_k = idx_topk,
                    .selected_stride = idx_topk,
                    .prefill_kv_len = slot_m,
                    .split_k = eff_split_k,
                    .scale = mla_scale,
                    .pad0 = 0,
                };
                try self.sub(rk, rk.k.sparse_mla_splitk_reduce.?, .{ n_heads_loc, slot_m, 1 }, .{ 256, 1, 1 }, red_args);
            }
        } else if (mtl != null and mtl.?.kv_quant_i8_g32 != null and mtl.?.sparse_mla_mqa_i8_nax != null and head_dim == 512 and
            (kv_owner_opt == null or rkv.main_kv_i8_vas[kv_owner_opt.?] != 0))
        {
            const split_k: u32 = if (slot_m == 1) 16 else if (slot_m <= 8) 8 else 1;
            const mqa_i8_args = abi.Hix2Ds41SparseMlaMqaI8Args{
                .q_va = slot_q_va,
                .window_va = win_layer_va,
                .recent_kv_va = slot_kv_va,
                .main_kv_i8_va = if (kv_owner_opt) |ko| rkv.main_kv_i8_vas[ko] else 0,
                .selected_va = sel_base_va,
                .sink_va = lay.attn_sink_va,
                .out_va = slot_o_va,
                .partial_o_va = rk.mla_part_o_va,
                .partial_lse_va = rk.mla_part_lse_va,
                .m_tokens = slot_m,
                .start_pos = slot_pos,
                .n_heads = n_heads_loc,
                .head_dim = head_dim,
                .window_cap = slot_kv.window_cap,
                .ratio = ratio,
                .selected_k = idx_topk,
                .selected_stride = idx_topk,
                .prefill_kv_len = slot_m,
                .split_k = split_k,
                .scale = mla_scale,
                .pad0 = 0,
                .main_kv_sc_va = if (kv_owner_opt) |ko| rkv.main_kv_sc_vas[ko] else 0,
            };
            try self.sub(rk, mtl.?.sparse_mla_mqa_i8_nax.?, .{ (n_heads_loc + 31) / 32, slot_m, split_k }, .{ 256, 1, 1 }, mqa_i8_args);
            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .sparse_mla_mqa_i8_pos });
            if (split_k > 1) {
                const mqa_reduce_args = abi.Hix2Ds41SparseMlaMqaArgs{
                    .q_va = slot_q_va,
                    .window_va = win_layer_va,
                    .recent_kv_va = slot_kv_va,
                    .main_kv_va = if (kv_owner_opt) |ko| rkv.main_kv_vas[ko] else 0,
                    .selected_va = sel_base_va,
                    .sink_va = lay.attn_sink_va,
                    .out_va = slot_o_va,
                    .partial_o_va = rk.mla_part_o_va,
                    .partial_lse_va = rk.mla_part_lse_va,
                    .m_tokens = slot_m,
                    .start_pos = slot_pos,
                    .n_heads = n_heads_loc,
                    .head_dim = head_dim,
                    .window_cap = slot_kv.window_cap,
                    .ratio = ratio,
                    .selected_k = idx_topk,
                    .selected_stride = idx_topk,
                    .prefill_kv_len = slot_m,
                    .split_k = split_k,
                    .scale = mla_scale,
                    .pad0 = 0,
                };
                try self.sub(rk, mtl.?.sparse_mla_splitk_reduce, .{ n_heads_loc, slot_m, 1 }, .{ 256, 1, 1 }, mqa_reduce_args);
            }
        } else if (mtl != null and mtl.?.sparse_mla_mqa_nax != null and head_dim == 512) {
            const split_k: u32 = if (slot_m == 1) 16 else if (slot_m <= 8) 8 else 1;
            const mqa_args = abi.Hix2Ds41SparseMlaMqaArgs{
                .q_va = slot_q_va,
                .window_va = win_layer_va,
                .recent_kv_va = slot_kv_va,
                .main_kv_va = if (kv_owner_opt) |ko| rkv.main_kv_vas[ko] else 0,
                .selected_va = sel_base_va,
                .sink_va = lay.attn_sink_va,
                .out_va = slot_o_va,
                .partial_o_va = rk.mla_part_o_va,
                .partial_lse_va = rk.mla_part_lse_va,
                .m_tokens = slot_m,
                .start_pos = slot_pos,
                .n_heads = n_heads_loc,
                .head_dim = head_dim,
                .window_cap = slot_kv.window_cap,
                .ratio = ratio,
                .selected_k = idx_topk,
                .selected_stride = idx_topk,
                .prefill_kv_len = slot_m,
                .split_k = split_k,
                .scale = mla_scale,
                .pad0 = 0,
            };
            try self.sub(rk, mtl.?.sparse_mla_mqa_nax.?, .{ (n_heads_loc + 31) / 32, slot_m, split_k }, .{ 256, 1, 1 }, mqa_args);
            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .sparse_mla_mqa_pos });
            if (split_k > 1) {
                try self.sub(rk, mtl.?.sparse_mla_splitk_reduce, .{ n_heads_loc, slot_m, 1 }, .{ 256, 1, 1 }, mqa_args);
            }
        } else if (!self.is_metal and head_dim <= 512 and rk.k.sparse_mla_mqa8_splitk != null and rk.k.sparse_mla_splitk_reduce != null) {
            const use_ring_now = (rkv.kv_stream != null and kv_owner_opt != null and rk.k.mla_kv_resolve_meta != null and rk.k.mla_kv_copy_misses != null and
                (if (rkv.main_kv_is_i8) rk.k.sparse_mla_mqa8_splitk_i8_ring != null else rk.k.sparse_mla_mqa8_splitk_ring != null));
            if (use_ring_now) {
                const ko = kv_owner_opt.?;
                const sel_va = sel_base_va;
                const ks = &rkv.kv_stream.?;
                const lo = ks.ownerLayout(ko);
                const causal_rows: u32 = (slot_pos + slot_m) / @max(ratio, 1);
                const per_tok_keys: usize = if (can_record_patch and sel_va == 0)
                    lo.n_host_blocks
                else
                    KvState.ringPerTokKeyBound(lo.n_host_blocks, causal_rows, idx_topk, sel_va != 0);
                const sub_m_max: u32 = try KvState.ringSubBatchTokens(lo.n_ring_slots, per_tok_keys, slot_m);
                const ring_k = if (rkv.main_kv_is_i8) rk.k.sparse_mla_mqa8_splitk_i8_ring.? else rk.k.sparse_mla_mqa8_splitk_ring.?;
                const need_mid_win_store = (sub_m_max < slot_m);
                if (can_record_patch and need_mid_win_store) return error.KvRingTooSmall;
                var m_off: u32 = 0;
                while (m_off < slot_m) {
                    const sub_m: u32 = @min(sub_m_max, slot_m - m_off);
                    const sub_sel_va: u64 = if (sel_va != 0) sel_va + @as(u64, m_off) * idx_topk * 4 else 0;
                    const sub_q_va: u64 = slot_q_va + @as(u64, m_off) * n_heads_loc * head_dim * 2;
                    const sub_o_va: u64 = slot_o_va + @as(u64, m_off) * n_heads_loc * head_dim * 2;
                    const sub_kv_va: u64 = slot_kv_va + @as(u64, m_off) * head_dim * 2;
                    if (can_record_patch) {
                        const dg_rank = &parity_graph.?.ranks[ri];
                        var item_idx: u32 = undefined;
                        var found = false;
                        for (dg_rank.ring_items.items) |existing| {
                            if (existing.owner == ko and existing.selected_va == sub_sel_va and existing.ratio == ratio and existing.selected_k == idx_topk and existing.m_tokens == sub_m) {
                                item_idx = existing.item_idx;
                                found = true;
                                break;
                            }
                        }
                        var ks_mut = &slot_kv.ranks[ri].kv_stream.?;
                        if (!found) {
                            item_idx = @intCast(dg_rank.ring_items.items.len);
                            if (item_idx >= ks_mut.cfg.max_items) return error.TooManyResolveItems;
                            try dg_rank.ring_items.append(self.allocator, .{
                                .item_idx = @intCast(item_idx),
                                .owner = @intCast(ko),
                                .ratio = ratio,
                                .selected_va = sub_sel_va,
                                .selected_k = idx_topk,
                                .m_tokens = sub_m,
                            });
                        }
                        try ks_mut.writeResolveItemAt(item_idx, .{
                            .selected_va = sub_sel_va,
                            .pos_start = slot_pos + m_off,
                            .m_tokens = sub_m,
                            .ratio = ratio,
                            .selected_k = idx_topk,
                            .selected_stride = idx_topk,
                            .use_sparse = if (sub_sel_va != 0) 1 else 0,
                        });
                        try self.sub(rk, rk.k.mla_kv_resolve_meta.?, mla_kvstream.MlaKvStream.resolveGrid(), ks_mut.resolveBlock(), ks_mut.makeResolveArgsAt(ko, item_idx, 1));
                    } else {
                        try self.syncRank(rk);
                        var ks_mut = &slot_kv.ranks[ri].kv_stream.?;
                        try ks_mut.writeResolveItems(&.{.{
                            .selected_va = sub_sel_va,
                            .pos_start = slot_pos + m_off,
                            .m_tokens = sub_m,
                            .ratio = ratio,
                            .selected_k = idx_topk,
                            .selected_stride = idx_topk,
                            .use_sparse = if (sub_sel_va != 0) 1 else 0,
                        }});
                        try self.sub(rk, rk.k.mla_kv_resolve_meta.?, mla_kvstream.MlaKvStream.resolveGrid(), ks_mut.resolveBlock(), ks_mut.makeResolveArgs(ko, 1));
                    }
                    var ks_mut = &slot_kv.ranks[ri].kv_stream.?;
                    try self.sub(rk, rk.k.mla_kv_copy_misses.?, ks_mut.copyMissesGrid(ko), ks_mut.copyMissesBlock(), ks_mut.makeCopyMissesArgs(ko));
                    const eff_split_k: u32 = if (sub_m <= 8)
                        selectMlaSplitK(rk.live_cus, n_heads_loc, sub_m, idx_topk, rk.mla_max_split_k)
                    else
                        1;
                    const ring_args = abi.Hix2Ds41SparseMlaMqaRingArgs{
                        .q_va = sub_q_va,
                        .window_va = win_layer_va,
                        .recent_kv_va = sub_kv_va,
                        .main_kv_va = ks.ringOwnerVa(ko),
                        .selected_va = sub_sel_va,
                        .sink_va = lay.attn_sink_va,
                        .out_va = sub_o_va,
                        .partial_o_va = rk.mla_part_o_va,
                        .partial_lse_va = rk.mla_part_lse_va,
                        .res_va = ks.resVa(ko),
                        .m_tokens = sub_m,
                        .start_pos = slot_pos + m_off,
                        .n_heads = n_heads_loc,
                        .head_dim = head_dim,
                        .window_cap = slot_kv.window_cap,
                        .ratio = ratio,
                        .selected_k = idx_topk,
                        .selected_stride = idx_topk,
                        .prefill_kv_len = sub_m,
                        .split_k = eff_split_k,
                        .scale = mla_scale,
                        .n_rows = @intCast(lo.n_host_blocks),
                        .n_slots = @intCast(lo.n_ring_slots),
                        .flags = if (rkv.main_kv_is_i8) abi.HIX2_DS41_MLA_FLAG_MAIN_KV_I8 else 0,
                    };
                    try self.sub(rk, ring_k, .{ (n_heads_loc + 7) / 8, sub_m, eff_split_k }, .{ 256, 1, 1 }, ring_args);
                    if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .sparse_mla_mqa_ring_pos });
                    if (eff_split_k > 1) {
                        const red_args = abi.Hix2Ds41SparseMlaMqaArgs{
                            .q_va = sub_q_va,
                            .window_va = win_layer_va,
                            .recent_kv_va = sub_kv_va,
                            .main_kv_va = ks.ringOwnerVa(ko),
                            .selected_va = ring_args.selected_va,
                            .sink_va = lay.attn_sink_va,
                            .out_va = sub_o_va,
                            .partial_o_va = rk.mla_part_o_va,
                            .partial_lse_va = rk.mla_part_lse_va,
                            .m_tokens = sub_m,
                            .start_pos = slot_pos + m_off,
                            .n_heads = n_heads_loc,
                            .head_dim = head_dim,
                            .window_cap = slot_kv.window_cap,
                            .ratio = ratio,
                            .selected_k = idx_topk,
                            .selected_stride = idx_topk,
                            .prefill_kv_len = sub_m,
                            .split_k = eff_split_k,
                            .scale = mla_scale,
                            .pad0 = ring_args.flags,
                        };
                        try self.sub(rk, rk.k.sparse_mla_splitk_reduce.?, .{ n_heads_loc, sub_m, 1 }, .{ 256, 1, 1 }, red_args);
                    }
                    did_ring_spotlight = true;
                    try self.maybeInvokeSpotlight(
                        rk,
                        ri,
                        li,
                        slot_pos + m_off,
                        sub_m,
                        sub_q_va,
                        win_layer_va,
                        sub_kv_va,
                        ks.ringOwnerVa(ko),
                        sub_sel_va,
                        ks.resVa(ko),
                        lay.attn_sink_va,
                        n_heads_loc,
                        head_dim,
                        mc.qk_rope_head_dim,
                        slot_kv.window_cap,
                        ratio,
                        idx_topk,
                        @intCast(lo.n_host_blocks),
                        @intCast(lo.n_ring_slots),
                        rkv.main_kv_is_i8,
                    );
                    if (need_mid_win_store) {
                        const sub_win_rows = @min(sub_m, slot_kv.window_cap);
                        const sub_win_skip = sub_m - sub_win_rows;
                        try self.sub(rk, rk.k.kv_window_store, .{ sub_win_rows, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41KvWindowStoreArgs{
                            .kv_va = sub_kv_va + @as(u64, sub_win_skip) * head_dim * 2,
                            .window_va = win_layer_va,
                            .m_tokens = sub_win_rows,
                            .start_pos = slot_pos + m_off + sub_win_skip,
                            .hidden = head_dim,
                            .window_cap = slot_kv.window_cap,
                        });
                    }
                    m_off += sub_m;
                }
                if (need_mid_win_store) did_ring_win_store = true;
            } else {
                if (li == 0) rk.mat_kv_valid = false;
                const split_k: u32 = selectMlaSplitK(rk.live_cus, n_heads_loc, slot_m, idx_topk, rk.mla_max_split_k);
                const eff_split_k = if (self.fitq2_ordered_verify and !rkv.main_kv_is_i8)
                    selectMlaSplitK(rk.live_cus, n_heads_loc, 1, idx_topk, rk.mla_max_split_k)
                else
                    soloMlaSplit(self.fitq2_reference_split and !rkv.main_kv_is_i8, rk.live_cus, n_heads_loc, slot_m, idx_topk, rk.mla_max_split_k, if (slot_m <= 8) split_k else 1);
                const use_i8_mla = rkv.main_kv_is_i8 and rk.k.sparse_mla_mqa8_splitk_i8 != null;
                var mat_consumers: usize = 0;
                if (kv_owner_opt) |ko| {
                    const idx_slot = lay.index_source_slot;
                    for (rk.w.layers) |l2| {
                        if (l2.kv_source_slot == ko and l2.index_source_slot == idx_slot) mat_consumers += 1;
                    }
                }
                const mat_k_opt = if (use_i8_mla) rk.k.materialize_selected_kv_i8 else rk.k.materialize_selected_kv_f16;
                const premat_k_opt = if (use_i8_mla) rk.k.sparse_mla_mqa8_splitk_i8_premat else rk.k.sparse_mla_mqa8_splitk_premat;
                const use_premat = (!can_record_patch and
                    kv_owner_opt != null and
                    sel_base_va != 0 and
                    idx_topk <= 512 and
                    mat_k_opt != null and
                    premat_k_opt != null and
                    shouldMaterializeSharedKv(self.is_metal, self.ranks.len, slot_m, slot_pos + slot_m, mat_consumers, head_dim, rk.mat_kv_va != 0));
                if (use_premat) {
                    const ko = kv_owner_opt.?;
                    const kv_ptr: usize = @intFromPtr(slot_kv);
                    const hit = rk.mat_kv_valid and
                        rk.mat_kv_kv_ptr == kv_ptr and
                        rk.mat_kv_owner == ko and
                        rk.mat_kv_sel_va == sel_base_va and
                        rk.mat_kv_pos == slot_pos and
                        rk.mat_kv_m == slot_m and
                        rk.mat_kv_k == idx_topk and
                        rk.mat_kv_is_i8 == use_i8_mla;
                    if (!hit) {
                        const mat_args = abi.Hix2Ds41MatKvArgs{
                            .src_kv_va = rkv.main_kv_vas[ko],
                            .selected_va = sel_base_va,
                            .out_kv_va = rk.mat_kv_va,
                            .res_va = 0,
                            .m_tokens = slot_m,
                            .selected_k = idx_topk,
                            .selected_stride = idx_topk,
                            .head_dim = head_dim,
                            .n_src_rows = 0,
                            .n_slots = 0,
                            .pad0 = 0,
                            .pad1 = 0,
                        };
                        try self.sub(rk, mat_k_opt.?, .{ idx_topk, slot_m, 1 }, .{ 128, 1, 1 }, mat_args);
                        rk.mat_kv_valid = true;
                        rk.mat_kv_kv_ptr = kv_ptr;
                        rk.mat_kv_owner = ko;
                        rk.mat_kv_sel_va = sel_base_va;
                        rk.mat_kv_pos = slot_pos;
                        rk.mat_kv_m = slot_m;
                        rk.mat_kv_k = idx_topk;
                        rk.mat_kv_is_i8 = use_i8_mla;
                    }
                }
                const mqa_args = abi.Hix2Ds41SparseMlaMqaArgs{
                    .q_va = slot_q_va,
                    .window_va = win_layer_va,
                    .recent_kv_va = slot_kv_va,
                    .main_kv_va = if (use_premat) rk.mat_kv_va else if (kv_owner_opt) |ko| rkv.main_kv_vas[ko] else 0,
                    .selected_va = sel_base_va,
                    .sink_va = lay.attn_sink_va,
                    .out_va = slot_o_va,
                    .partial_o_va = rk.mla_part_o_va,
                    .partial_lse_va = rk.mla_part_lse_va,
                    .m_tokens = slot_m,
                    .start_pos = slot_pos,
                    .n_heads = n_heads_loc,
                    .head_dim = head_dim,
                    .window_cap = slot_kv.window_cap,
                    .ratio = ratio,
                    .selected_k = idx_topk,
                    .selected_stride = idx_topk,
                    .prefill_kv_len = slot_m,
                    .split_k = eff_split_k,
                    .scale = mla_scale,
                    .pad0 = if (use_i8_mla) abi.HIX2_DS41_MLA_FLAG_MAIN_KV_I8 else 0,
                };
                const mqa_k = if (use_premat)
                    premat_k_opt.?
                else if (use_i8_mla)
                    rk.k.sparse_mla_mqa8_splitk_i8.?
                else
                    rk.k.sparse_mla_mqa8_splitk.?;
                try self.sub(rk, mqa_k, .{ (n_heads_loc + 7) / 8, slot_m, eff_split_k }, .{ 256, 1, 1 }, mqa_args);
                if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .sparse_mla_mqa_pos });
                if (eff_split_k > 1) {
                    try self.sub(rk, rk.k.sparse_mla_splitk_reduce.?, .{ n_heads_loc, slot_m, 1 }, .{ 256, 1, 1 }, mqa_args);
                }
            }
        } else {
            const use_mqa8 = (!self.is_metal and head_dim <= 512 and (slot_m >= 4 or n_heads_loc >= 32) and rk.k.sparse_mla_mqa8 != null);
            const mla_kern = if (use_mqa8) rk.k.sparse_mla_mqa8.? else rk.k.sparse_mla;
            const mla_gx: u32 = if (use_mqa8) (n_heads_loc + 7) / 8 else n_heads_loc;
            const mla_bx: u32 = if (use_mqa8) 256 else 128;
            try self.sub(rk, mla_kern, .{ mla_gx, slot_m, 1 }, .{ mla_bx, 1, 1 }, abi.Hix2Ds41SparseMlaArgs{
                .q_va = slot_q_va,
                .window_va = win_layer_va,
                .recent_kv_va = slot_kv_va,
                .main_kv_va = if (kv_owner_opt) |ko| rkv.main_kv_vas[ko] else 0,
                .selected_va = sel_base_va,
                .sink_va = lay.attn_sink_va,
                .out_va = slot_o_va,
                .m_tokens = slot_m,
                .start_pos = slot_pos,
                .n_heads = n_heads_loc,
                .head_dim = head_dim,
                .window_cap = slot_kv.window_cap,
                .ratio = ratio,
                .selected_k = idx_topk,
                .selected_stride = idx_topk,
                .prefill_kv_len = slot_m,
                .scale = mla_scale,
            });
            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .sparse_mla_pos });
        }

        if (!did_ring_spotlight and !rkv.main_kv_is_rkv) {
            try self.maybeInvokeSpotlight(
                rk,
                ri,
                li,
                slot_pos,
                slot_m,
                slot_q_va,
                win_layer_va,
                slot_kv_va,
                if (kv_owner_opt) |ko| rkv.main_kv_vas[ko] else 0,
                sel_base_va,
                0,
                lay.attn_sink_va,
                n_heads_loc,
                head_dim,
                mc.qk_rope_head_dim,
                slot_kv.window_cap,
                ratio,
                idx_topk,
                0,
                0,
                rkv.main_kv_is_i8,
            );
        }

        if (!did_ring_win_store) {
            const store = lastWindow(slot_kv.window_cap, head_dim, slot_pos, slot_m, slot_kv_va, win_layer_va);
            try self.sub(rk, rk.k.kv_window_store, .{ store.m_tokens, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, store);
            if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .win_store_pos });
        }

        try self.sub(rk, rk.k.rope_partial, .{ n_heads_loc, slot_m, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
            .x_va = slot_o_va,
            .m_tokens = slot_m,
            .n_heads = n_heads_loc,
            .head_dim = head_dim,
            .rope_dim = mc.qk_rope_head_dim,
            .start_pos = slot_pos,
            .pos_stride = 1,
            .inverse = 1,
            .compressed = compressed,
            .orig_max_pos = orig_pos,
            .theta = rope_theta,
            .factor = mc.rope_compress_factor,
            .beta_fast = mc.rope_compress_beta_fast,
            .beta_slow = mc.rope_compress_beta_slow,
            .pad0 = 0,
        });
        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });
    }

    pub fn attachSteer(
        self: *Runner,
        io: std.Io,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        steer_file: []const u8,
        steer_alpha: ?f32,
        steer_layers: ?[]const u8,
        steer_allow_hook_mismatch: bool,
    ) !void {
        var dev_indices: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
        for (self.ranks, 0..) |*rk, ri| dev_indices[ri] = rk.dev_idx;
        const st = try DeepSeek41SteerRuntime.init(
            self.allocator,
            io,
            self.device,
            hsaco_dir,
            dev_indices[0..self.ranks.len],
            &self.ranks[0].w.mc,
            self.rcfg.max_chunk,
            steer_file,
            steer_alpha,
            steer_layers,
            steer_allow_hook_mismatch,
            mem_kind,
        );
        if (self.steer) |*old| old.deinit();
        self.steer = st;
    }

    pub fn attachActProg(
        self: *Runner,
        io: std.Io,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        prog: *const glp.ActProg,
        hook_point: glp.HookPoint,
        layer_active: []const bool,
        default_alpha: f32,
        alloc_probe_out: bool,
    ) !void {
        var dev_indices: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
        for (self.ranks, 0..) |*rk, ri| dev_indices[ri] = rk.dev_idx;
        const ap = try DeepSeek41ActProgRuntime.init(
            self.allocator,
            io,
            self.device,
            hsaco_dir,
            dev_indices[0..self.ranks.len],
            &self.ranks[0].w.mc,
            self.rcfg.max_chunk,
            prog,
            hook_point,
            layer_active,
            default_alpha,
            alloc_probe_out,
            mem_kind,
        );
        if (self.act_prog) |*old| old.deinit();
        self.act_prog = ap;
    }

    fn anyNonZeroAlpha(alphas: []const f32) bool {
        for (alphas) |a| {
            if (a != 0.0) return true;
        }
        return false;
    }

    fn anyNonZeroOptAlpha(alphas: []const ?f32, default_alpha: f32) bool {
        for (alphas) |a_opt| {
            if ((a_opt orelse default_alpha) != 0.0) return true;
        }
        return false;
    }

    fn prepareSteerUniform(self: *Runner, m_tokens: u32, req_alpha: ?f32, allow_skip_zero: bool) !SteerStepCtx {
        if (self.steer == null and self.act_prog == null) return .{};
        var ctx = SteerStepCtx{};
        if (self.steer) |*st| {
            const eff_a = req_alpha orelse st.default_alpha;
            if (st.plan.enabled and (!allow_skip_zero or st.activeForAlpha(eff_a))) {
                ctx.glp_active = true;
                ctx.glp_hook = st.plan.hook_point;
                try st.prepareStepUniform(m_tokens, req_alpha, &ctx.glp_ctxs);
            }
        }
        if (self.act_prog) |*ap| {
            const eff_a = req_alpha orelse ap.default_alpha;
            if (!allow_skip_zero or ap.activeForAlpha(eff_a)) {
                ctx.act_prog_active = true;
                ctx.act_prog_hook = ap.hook_point;
                try ap.prepareStepUniform(m_tokens, req_alpha, &ctx.act_prog_ctxs);
            }
        }
        ctx.active = ctx.glp_active or ctx.act_prog_active;
        return ctx;
    }

    // The gfx1030 kernel loops over eight-row chunks with pad0=1.
    // Restrict this to the joint, sharded FITQ2 path. Keep the existing
    // small-batch policy independent of the opt-in experiment.
    fn markPhase(self: *Runner, slot: usize, bucket: u8, all_ranks: bool) !void {
        try self.device.submitBarrierEx(self.ranks[0].q, &.{}, &self.prof_ts_sigs[slot], .{ .flush_doorbell = false });
        if (all_ranks) {
            for (1..self.ranks.len) |ri| {
                const sig = &self.prof_other_rank_sigs[(ri - 1) * self.prof_ts_sigs.len + slot];
                try self.device.submitBarrierEx(self.ranks[ri].q, &.{}, sig, .{ .flush_doorbell = false });
            }
        }
        self.prof_ts_buckets[slot] = bucket;
    }

    fn wideHead(enabled: bool, tp: usize, sharded: bool, joint: bool, rows: u32) bool {
        return enabled and tp == 4 and sharded and joint and rows > 8 and rows <= 24;
    }

    test "deepseek41 FITQ2 head groups stop at the TP4 joint boundary" {
        for (0..27) |r| {
            const m: u32 = @intCast(r);
            try std.testing.expectEqual(m > 8 and m <= 24, wideHead(true, 4, true, true, m));
            for ([_]usize{ 1, 2, 8 }) |tp| try std.testing.expect(!wideHead(true, tp, true, true, m));
            try std.testing.expect(!wideHead(false, 4, true, true, m));
            try std.testing.expect(!wideHead(true, 4, false, true, m));
            try std.testing.expect(!wideHead(true, 4, true, false, m));
        }
    }

    pub fn sampleDecode(self: *const Runner, token_count: usize, start_pos: u32) bool {
        return token_count > 0 and token_count <= 8 and self.prof_decode_remaining > 0 and start_pos >= self.prof_decode_from;
    }

    fn prepareSteerSlices(self: *Runner, tok_alphas: []const f32) !SteerStepCtx {
        if (self.steer == null and self.act_prog == null) return .{};
        var ctx = SteerStepCtx{};
        if (self.steer) |*st| {
            if (st.plan.enabled and (st.plan.mode.isV5() or anyNonZeroAlpha(tok_alphas))) {
                ctx.glp_active = true;
                ctx.glp_hook = st.plan.hook_point;
                try st.prepareStepSlices(tok_alphas, &ctx.glp_ctxs);
            }
        }
        if (self.act_prog) |*ap| {
            if ((ap.ranks[0].flags & abi.HIX2_ACT_PROG_ARG_FLAG_ALLOW_ZERO_ALPHA) != 0 or anyNonZeroAlpha(tok_alphas)) {
                ctx.act_prog_active = true;
                ctx.act_prog_hook = ap.hook_point;
                try ap.prepareStepSlices(tok_alphas, &ctx.act_prog_ctxs);
            }
        }
        ctx.active = ctx.glp_active or ctx.act_prog_active;
        return ctx;
    }

    fn prepareSteerOptSlices(self: *Runner, tok_alphas: []const ?f32) !SteerStepCtx {
        if (self.steer == null and self.act_prog == null) return .{};
        var ctx = SteerStepCtx{};
        if (self.steer) |*st| {
            if (st.plan.enabled and (st.plan.mode.isV5() or anyNonZeroOptAlpha(tok_alphas, st.default_alpha))) {
                ctx.glp_active = true;
                ctx.glp_hook = st.plan.hook_point;
                try st.prepareStepOptSlices(tok_alphas, &ctx.glp_ctxs);
            }
        }
        if (self.act_prog) |*ap| {
            if ((ap.ranks[0].flags & abi.HIX2_ACT_PROG_ARG_FLAG_ALLOW_ZERO_ALPHA) != 0 or anyNonZeroOptAlpha(tok_alphas, ap.default_alpha)) {
                ctx.act_prog_active = true;
                ctx.act_prog_hook = ap.hook_point;
                try ap.prepareStepOptSlices(tok_alphas, &ctx.act_prog_ctxs);
            }
        }
        ctx.active = ctx.glp_active or ctx.act_prog_active;
        return ctx;
    }

    fn patchDecodeGraphSteer(self: *const Runner, dg: *DecodeParityGraph, start_pos: u32, steer_ctx: SteerStepCtx) void {
        _ = start_pos;
        if (!steer_ctx.active) return;
        for (0..self.ranks.len) |ri| {
            for (dg.ranks[ri].steer_patches.items) |sp| {
                const seg = &(dg.ranks[ri].segs[sp.seg_idx] orelse continue);
                const hp = seg.kernarg_buf.host_ptr orelse continue;
                const alphas_va = if (sp.is_act_prog) steer_ctx.act_prog_ctxs[ri].alphas_va else steer_ctx.glp_ctxs[ri].alphas_va;
                const masks_va = if (sp.is_act_prog) steer_ctx.act_prog_ctxs[ri].masks_va else steer_ctx.glp_ctxs[ri].masks_va;
                if (alphas_va != 0) writeScalar(hp, sp.ka_off + sp.alphas_off, u64, alphas_va);
                if (masks_va != 0) writeScalar(hp, sp.ka_off + sp.masks_off, u64, masks_va);
            }
        }
    }

    fn submitSteerSite(
        self: *const Runner,
        parity_graph: ?*DecodeParityGraph,
        cur_seg: u8,
        steer_ctx: SteerStepCtx,
        site_kind: enum { attn_sub_out, ffn_sub_out, post_layer },
        layer: usize,
        m_tokens: u32,
    ) !void {
        if (!steer_ctx.active) return;
        const is_sub_out = (site_kind != .post_layer);
        const dtype: glp_runtime.TensorDtype = if (is_sub_out) .f16 else .f32;
        const l_u32: u32 = @intCast(layer);

        if (steer_ctx.glp_active) {
            if (self.steer) |*st| {
                const fires = switch (site_kind) {
                    .attn_sub_out => st.isLayerActive(layer) and (st.plan.hook_point == .attn_out_pre_residual or st.plan.hook_point == .hc_fold_pre_engram),
                    .ffn_sub_out => st.isLayerActive(layer) and st.plan.hook_point == .ffn_out_pre_residual,
                    .post_layer => st.isLayerActive(layer) and (st.plan.hook_point == .residual_stream_post_layer or st.plan.hook_point == .hc_fold_pre_engram),
                };
                if (fires) {
                    const a_off: u32 = if (st.plan.mode.isV5())
                        @offsetOf(abi.Hix2GlpV5Args, "tok_alphas_va")
                    else
                        @offsetOf(abi.Hix2GlpArgs, "tok_alphas_va");
                    const m_off: u32 = if (st.plan.mode.isV5())
                        @offsetOf(abi.Hix2GlpV5Args, "tok_layer_masks_va")
                    else
                        @offsetOf(abi.Hix2GlpArgs, "tok_layer_masks_va");
                    for (self.ranks, 0..) |*rk, ri| {
                        const x_va = if (is_sub_out) rk.delta_va else rk.res_va;
                        const seg_idx: u8 = if (ri == 0) cur_seg else 0;
                        // Record into per-runtime RankDecodeGraph.steer_patches so GLP and ASP
                        // never collide on shared AqlGraph.patches slots during replay.
                        try st.ranks[ri].submitSiteEx(
                            rk.q,
                            null,
                            false,
                            steer_ctx.glp_ctxs[ri],
                            st.plan.hook_point,
                            l_u32,
                            m_tokens,
                            x_va,
                            dtype,
                            true,
                            is_sub_out,
                        );
                        if (parity_graph) |pg| {
                            const g = &(pg.ranks[ri].segs[seg_idx].?);
                            try pg.ranks[ri].steer_patches.append(self.allocator, .{
                                .seg_idx = seg_idx,
                                .ka_off = g.last_ka_off,
                                .alphas_off = a_off,
                                .masks_off = m_off,
                                .is_act_prog = false,
                            });
                        }
                    }
                }
            }
        }
        if (steer_ctx.act_prog_active) {
            if (self.act_prog) |*ap| {
                const fires = switch (site_kind) {
                    .attn_sub_out => ap.isLayerActive(layer) and (ap.hook_point == .attn_out_pre_residual or ap.hook_point == .hc_fold_pre_engram),
                    .ffn_sub_out => ap.isLayerActive(layer) and ap.hook_point == .ffn_out_pre_residual,
                    .post_layer => ap.isLayerActive(layer) and (ap.hook_point == .residual_stream_post_layer or ap.hook_point == .hc_fold_pre_engram),
                };
                if (fires) {
                    for (self.ranks, 0..) |*rk, ri| {
                        const x_va = if (is_sub_out) rk.delta_va else rk.res_va;
                        const seg_idx: u8 = if (ri == 0) cur_seg else 0;
                        try ap.submitSite(
                            ri,
                            rk.q,
                            null,
                            false,
                            steer_ctx.act_prog_ctxs[ri],
                            l_u32,
                            m_tokens,
                            x_va,
                            dtype,
                            is_sub_out,
                        );
                        if (parity_graph) |pg| {
                            const g = &(pg.ranks[ri].segs[seg_idx].?);
                            try pg.ranks[ri].steer_patches.append(self.allocator, .{
                                .seg_idx = seg_idx,
                                .ka_off = g.last_ka_off,
                                .alphas_off = @offsetOf(glp_runtime.ActProgArgs, "tok_alphas_va"),
                                .masks_off = @offsetOf(glp_runtime.ActProgArgs, "tok_layer_masks_va"),
                                .is_act_prog = true,
                            });
                        }
                    }
                }
            }
        }
    }

    const SpanStepMode = enum {
        full,
        phase_a,
        phase_b,
    };

    // A single lane runs at a time on the compute queues. Keep the active
    // expert bank until the last lane has submitted the layer's GEMMs.
    const TailPass = struct { layer: usize, lane: usize, last: bool, rows: u32, prefix: bool = false, kv_only: bool = false };
    pub const TailInput = struct {
        kv: *KvState,
        ngram: *engram_mod.NgramHashState,
        tokens: []const u32,
        pos: u32,
        greedy: u32 = 0,
    };
    const TailStore = struct {
        res: u64,
        prev: u64,
        selected: [16]u64,

        fn snapshot(rk: *const RankState) TailStore {
            return .{ .res = rk.res_va, .prev = rk.prev_gates_va, .selected = rk.selected_slots };
        }
        fn bind(store: TailStore, rk: *RankState) void {
            rk.res_va = store.res;
            rk.prev_gates_va = store.prev;
            rk.selected_slots = store.selected;
        }
        fn bytes(rows: usize) usize {
            return rows * 5120 * 4 * 4 + computeSelAllocRows(rows, 4) * (mhc_gates_cols * 4 + 512 * 4) + 3 * 256;
        }
        fn allocate(a: *VramArena, rows: usize) !TailStore {
            const pad = computeSelAllocRows(rows, 4);
            return .{
                .res = (try a.alloc(rows * 5120 * 4 * 4, 256)).va,
                .prev = (try a.alloc(pad * mhc_gates_cols * 4, 256)).va,
                // Each new index source supersedes the previous selection.
                // Only allow a monotonic chain of owners, checked below.
                .selected = @splat((try a.alloc(pad * 512 * 4, 256)).va),
            };
        }
    };

    // Every rank owns at most 1024 query rows. Keep the layer 20
    // partition when tapering later queries and give each lane its own
    // quarter of the compact candidate-list allocation.
    fn tailCandidateRow(part: TailPass, rank: usize, first: u32, n: u32) !u32 {
        const shard = computeIdxTokenShard(part.rows, 4, rank);
        if (part.lane >= 4 or rank >= 4 or shard.m_loc > 1024 or first < shard.m_start or
            first + n > shard.m_start + shard.m_loc) return error.InvalidArgs;
        return @as(u32, @intCast(part.lane)) * 1024 + first - shard.m_start;
    }

    fn tailBudget(inputs: []const TailInput, max_seq_len: usize) ?usize {
        if (inputs.len < 2 or inputs.len > 4) return null;
        var bytes: usize = 0;
        for (inputs, 0..) |item, lane| {
            const rows = item.tokens.len;
            if (rows < 2688 or rows > 4096 or item.pos == 0 or
                @as(usize, item.pos) + rows > @min(max_seq_len, 73728) or
                @as(usize, item.pos) + rows < 4096) return null;
            for (inputs[0..lane]) |prev| {
                if (prev.kv == item.kv or prev.ngram == item.ngram) return null;
            }
            if (lane > (if (max_seq_len == 262144) @as(usize, 2) else 0)) bytes += TailStore.bytes(rows);
        }
        const cap: usize = if (max_seq_len == 73728) 1024 else if (max_seq_len == 262144) 336 else return null;
        return if (bytes <= cap * 1024 * 1024) bytes else null;
    }

    // Keep exactly the 256 DSpark seed rows used by the tapered path.
    // Rank tap buffers already have capacity for the 4096-row prefill.
    pub fn forwardSharedTails(self: *Runner, inputs: []TailInput) !bool {
        const bytes = tailBudget(inputs, self.rcfg.max_seq_len) orelse return false;
        if (self.ranks.len != 4 or self.is_metal or self.tp_group == null or self.rcfg.max_chunk != 4096 or
            self.prof_phases or self.prof_prefill or self.tail_pass != null or !self.fitq2_taper) return false;
        const mc = &self.ranks[0].w.mc;
        if (mc.num_hidden_layers != 40 or mc.hidden_size != 5120 or mc.hc_count != 4 or
            mc.sliding_window_size != 128 or mc.indexer_budget != 512 or mc.candidate_source_layer_id != 20 or
            mc.indexer_head_dim != 128 or mc.indexer_n_heads != 32 or mc.dspark_target_layer_ids_len != 3 or
            mc.dspark_target_layer_ids[0] != 37 or mc.dspark_target_layer_ids[1] != 38 or mc.dspark_target_layer_ids[2] != 39) return false;
        for (self.ranks, 0..) |*rk, ri| {
            if (rk.rank != ri or self.device.gfxTarget(rk.dev_idx) != hal.parseGfxTarget("gfx1030") or
                rk.w.quant_mode != .fitq2 or rk.w.fitq2_pager == null or !rk.w.fitq2_pager.?.canUsePrefillDualStage() or
                rk.cand_idx_cap != 16384 or !rk.use_i8_idx or rk.k.indexer_score_i8_compact == null or
                rk.k.indexer_topk_radix == null or rk.idx_sel_shard_va == 0 or self.rank_dspark_taps_va[ri] == 0) return false;
            var owner: ?usize = null;
            for (rk.w.layers, 0..) |lay, li| {
                if (li >= 15 and lay.engram != null) return false;
                if (lay.is_index_source) owner = lay.index_source_slot;
                if (lay.index_source_slot) |idx| {
                    if (owner == null or owner.? != idx) return false;
                }
                // The dense mask is scratch. Persistent compact candidates
                // and their counts are separate for each sequence.
                if (li > 20 and lay.is_index_source) {
                    const k = lay.kv_source_slot orelse return false;
                    for (inputs) |item| if (item.kv.ranks[ri].index_k_i8_vas[k] == 0) return false;
                }
            }
            if (rk.cand_mask_va == 0) return false;
        }
        // At 262K capacity we have a 1024 MiB dense candidate mask.
        // The 73,728-position guard limits writes to its first 288 MiB.
        // Reserve 320 MiB, then borrow the remainder for lanes one and two.
        const borrow = self.rcfg.max_seq_len == 262144;
        if (borrow and maxCompressedLen(mc, self.rcfg.max_seq_len) < 262144) return false;
        var stores: [4][4]TailStore = undefined;
        var arena: [4]VramArena = undefined;
        var allocated: usize = 0;
        defer for (arena[0..allocated]) |*a| a.deinit(self.device);
        for (self.ranks, 0..) |*rk, ri| {
            stores[0][ri] = TailStore.snapshot(rk);
            if (bytes > 0) {
                arena[ri] = VramArena.init(self.device, rk.dev_idx, bytes, .device_cached) catch return false;
                allocated += 1;
            }
            var spare = rk.scratch_arena;
            if (borrow) {
                spare.buf.va = rk.cand_mask_va + 320 * 1024 * 1024;
                spare.buf.size = 704 * 1024 * 1024;
                spare.offset = 0;
            }
            for (inputs[1..], 1..) |item, lane| {
                const pool = if (borrow and lane <= 2) &spare else &arena[ri];
                stores[lane][ri] = try TailStore.allocate(pool, item.tokens.len);
            }
        }
        defer {
            self.tail_pass = null;
            for (self.ranks, 0..) |*rk, ri| stores[0][ri].bind(rk);
        }
        errdefer {
            self.syncAll() catch {};
            for (self.ranks) |*rk| rk.w.fitq2_pager.?.drainPrefillColdStage(rk.q) catch {};
        }
        // The last Engram table is on layer 14. Process it before sharing
        // the remaining 25 stages, preserving the per-request ngram state.
        for (inputs, 0..) |item, lane| {
            for (self.ranks, 0..) |*rk, ri| stores[lane][ri].bind(rk);
            _ = try self.forwardPrefixOrStep(item.kv, item.tokens, item.pos, item.ngram, false, null, null, false, 15);
        }
        for (self.ranks) |*rk| try rk.w.fitq2_pager.?.beginPrefillColdStage(15);
        for (15..40) |li| {
            if (li < 39) for (self.ranks) |*rk| {
                try rk.w.fitq2_pager.?.beginPrefillColdStage(li + 1);
            };
            for (inputs, 0..) |*item, lane| {
                for (self.ranks, 0..) |*rk, ri| stores[lane][ri].bind(rk);
                self.tail_pass = .{ .layer = li, .lane = lane, .rows = @intCast(item.tokens.len), .last = lane + 1 == inputs.len };
                try self.runForwardImpl(item.kv, item.tokens, item.pos, null, true, false, false, 0, null, false, null, null, true, false, null, .{}, false);
                if (li == 39) {
                    try self.syncAll();
                    const rk0 = &self.ranks[0];
                    try rk0.scratch_arena.copyOut(self.device, std.mem.asBytes(&item.greedy), .{
                        .va = rk0.next_tok_s.va,
                        .offset = rk0.next_tok_s.offset,
                        .size = 4,
                    });
                }
            }
        }
        for (self.ranks) |*rk| try rk.w.fitq2_pager.?.drainPrefillColdStage(rk.q);
        std.debug.print("[fitq2-shared-tail] requests={d} layers=25 extra_bytes={d}\n", .{ inputs.len, bytes });
        return true;
    }

    const PairSchedule = struct {
        overlap: bool,
        trace: bool,
        joins: [2]i64 = @splat(0),
        syncs: [3]i64 = @splat(0),
        ready: [2]i64 = @splat(0),

        fn elapsed(r: *Runner, start: std.Io.Timestamp) i64 {
            return @intCast(@divTrunc(start.durationTo(std.Io.Timestamp.now(r.io, .awake)).nanoseconds, 1000));
        }

        // Bracket layer submissions without waiting on any marker. The
        // ordinary final synchronization dominates all these packets.
        fn emit(p: *const PairSchedule, r: *Runner) void {
            std.debug.print("[fitq2-pair-host] overlap={} joins={d},{d} syncs={d},{d},{d} ready={d},{d}\n", .{
                p.overlap, p.joins[0], p.joins[1], p.syncs[0], p.syncs[1], p.syncs[2], p.ready[0], p.ready[1],
            });
            for (0..4) |ri| {
                var times: [45]u64 = undefined;
                for (&times, 0..) |*ts, i| {
                    const sig = if (ri == 0) &r.prof_ts_sigs[i] else &r.prof_other_rank_sigs[(ri - 1) * r.prof_ts_sigs.len + i];
                    ts.* = r.device.readSignalTs(sig).end_ts;
                }
                std.debug.print("[fitq2-pair-gpu] rank={d} hz={d} ticks={any}\n", .{ ri, r.prof_sys_freq, times });
            }
        }
    };

    // Process layer zero separately to keep embedding uploads and each
    // sequence's Engram state intact. Stages 1..20 reuse both weight banks
    // across two independent requests. No later layers use these rows.
    pub fn pairedPrefixes(self: *Runner, items: [2]TailInput, overlap: bool, trace: bool) !bool {
        if (self.ranks.len != 4 or self.is_metal or self.rcfg.allow_no_engram or
            self.rcfg.max_seq_len != 262144 or self.rcfg.max_chunk != 4096 or
            self.prof_phases or self.prof_prefill or self.tail_pass != null or self.fitq2_taper or
            self.tp_group == null or self.prefetch_eng.active or self.ranks[0].w.engram == null or
            self.ranks[0].w.has_offloaded_moe or items[0].kv == items[1].kv or items[0].ngram == items[1].ngram)
            return false;
        for (items) |item| {
            if (item.tokens.len != 4096 or item.pos == 0 or item.pos > 73728 - 4096) return false;
        }
        const mc = &self.ranks[0].w.mc;
        if (mc.num_hidden_layers != 40 or mc.hidden_size != 5120 or mc.hc_count != 4 or
            mc.indexer_budget != 512 or mc.candidate_source_layer_id != 20 or
            maxCompressedLen(mc, self.rcfg.max_seq_len) < 262144) return false;
        var stores: [2][4]TailStore = undefined;
        for (self.ranks, 0..) |*rk, ri| {
            if (rk.rank != ri or self.device.gfxTarget(rk.dev_idx) != hal.parseGfxTarget("gfx1030") or
                rk.w.quant_mode != .fitq2 or rk.engram_arena == null or rk.w.fitq2_pager == null or
                !rk.w.fitq2_pager.?.canUsePrefillDualStage() or rk.cand_mask_va == 0) return false;
            var owner: ?usize = null;
            for (rk.w.layers[0..21]) |lay| {
                if (lay.is_index_source) owner = lay.index_source_slot;
                if (lay.index_source_slot) |idx| if (owner != idx) return false;
            }
            stores[0][ri] = TailStore.snapshot(rk);
            // No dense candidate mask consumer precedes or includes layer
            // 20. Retain the same 320 MiB margin as the shared suffix.
            var spare = rk.scratch_arena;
            spare.buf.va = rk.cand_mask_va + 320 * 1024 * 1024;
            spare.buf.size = 704 * 1024 * 1024;
            spare.offset = 0;
            stores[1][ri] = try TailStore.allocate(&spare, 4096);
        }
        defer {
            self.tail_pass = null;
            for (self.ranks, 0..) |*rk, ri| stores[0][ri].bind(rk);
        }
        errdefer {
            self.cancelPrefetchEngram();
            self.syncAll() catch {};
            for (self.ranks) |*rk| rk.w.fitq2_pager.?.drainPrefillColdStage(rk.q) catch {};
        }
        if (trace and (self.prof_ts_sigs.len < 45 or self.prof_ts_buckets.len < 45 or
            self.prof_other_rank_sigs.len < 3 * self.prof_ts_sigs.len)) return error.InvalidTraceConfig;
        var schedule = PairSchedule{ .overlap = overlap, .trace = trace };
        self.pair_schedule = &schedule;
        defer self.pair_schedule = null;
        if (overlap) {
            self.engram_async_slots[1].waitIdle();
            self.engram_async_slots[1].predecessor = &self.engram_async_slots[0];
        }
        defer if (overlap) {
            // Also runs on a submission error. Neither buffer can be
            // reused while the second worker still observes the first.
            self.engram_async_slots[0].join();
            self.engram_async_slots[1].join();
            self.engram_async_slots[1].predecessor = null;
        };
        if (trace) try self.markPhase(0, 0, true);
        for (items, 0..) |item, lane| {
            for (self.ranks, 0..) |*rk, ri| stores[lane][ri].bind(rk);
            try self.startPrefetchEngram(item.kv, .{
                .tokens = item.tokens,
                .start_pos = item.pos,
                .ngram_opt = item.ngram,
                .slot_window = null,
            }, @intCast(lane));
            if (!self.prefetch_eng.matches(item.kv.window_va, item.pos, item.tokens)) return error.InvalidPrefixPair;
            _ = try self.forwardPrefixOrStep(item.kv, item.tokens, item.pos, item.ngram, false, null, null, false, 1);
            if (trace) try self.markPhase(1 + lane, 0, true);
        }
        for (self.ranks) |*rk| try rk.w.fitq2_pager.?.beginPrefillColdStage(1);
        const kv_only = self.canEndAtKeys(items[0].kv) and self.canEndAtKeys(items[1].kv);
        for (1..21) |li| {
            if (li < 20 and !(kv_only and li == 19)) for (self.ranks) |*rk| try rk.w.fitq2_pager.?.beginPrefillColdStage(li + 1);
            for (items, 0..) |item, lane| {
                for (self.ranks, 0..) |*rk, ri| stores[lane][ri].bind(rk);
                self.tail_pass = .{ .layer = li, .lane = lane, .last = lane == 1, .rows = 4096, .prefix = true, .kv_only = kv_only };
                try self.runForwardImpl(item.kv, item.tokens, item.pos, null, false, false, false, @intCast(lane), &self.engram_async_slots[lane], false, null, 21, true, false, null, .{}, false);
                if (trace) try self.markPhase(1 + li * 2 + lane, 0, true);
            }
        }
        const sync_begin = if (trace) std.Io.Timestamp.now(self.io, .awake) else undefined;
        try self.syncAll();
        if (trace) schedule.syncs[2] = PairSchedule.elapsed(self, sync_begin);
        for (self.ranks) |*rk| try rk.w.fitq2_pager.?.drainPrefillColdStage(rk.q);
        if (trace) schedule.emit(self);
        if (overlap) std.debug.print("[fitq2-pair-overlap] rows=8192\n", .{});
        std.debug.print("[fitq2-prefix-pair] pos0={d} pos1={d} rows=4096 layers=20\n", .{ items[0].pos, items[1].pos });
        return true;
    }

    // Suspend before layer 20 creates the sparse candidate set. The last
    // Engram is in the first half and all DSpark taps are in the second.
    // Decode between halves may reuse every ordinary per-rank scratch buffer.
    pub const MixedTail = struct {
        pos: u32,
        rows: u32,
        window: u64,
        arenas: [4]VramArena = undefined,
        stores: [4]TailStore = undefined,
        count: usize = 0,

        pub fn release(state: *MixedTail, device: hal.DeviceHAL) void {
            for (state.arenas[0..state.count]) |*arena| arena.deinit(device);
            state.count = 0;
        }

        fn swap(state: *MixedTail, ranks: []RankState) void {
            for (ranks, 0..) |*rk, ri| {
                const old = TailStore.snapshot(rk);
                state.stores[ri].bind(rk);
                state.stores[ri] = old;
            }
        }

        fn matches(state: *const MixedTail, pos: u32, rows: usize, window: u64) bool {
            return state.count == 4 and state.pos == pos and state.rows == rows and state.window == window;
        }
    };

    pub fn suspendMixed(self: *Runner, item: TailInput) !?MixedTail {
        if (self.ranks.len != 4 or self.is_metal or self.tp_group == null or self.rcfg.max_chunk != 4096 or
            self.rcfg.max_seq_len != 262144 or self.prof_phases or self.prof_prefill or self.tail_pass != null or
            self.fitq2_taper or item.tokens.len != 896 or item.pos == 0 or
            @as(usize, item.pos) + item.tokens.len > self.rcfg.max_seq_len) return null;
        const mc = &self.ranks[0].w.mc;
        if (mc.num_hidden_layers != 40 or mc.hidden_size != 5120 or mc.hc_count != 4 or
            mc.sliding_window_size != 128 or mc.indexer_budget != 512 or mc.candidate_source_layer_id != 20 or
            mc.dspark_target_layer_ids_len != 3 or mc.dspark_target_layer_ids[0] != 37 or
            mc.dspark_target_layer_ids[1] != 38 or mc.dspark_target_layer_ids[2] != 39) return null;
        for (self.ranks, 0..) |*rk, ri| {
            if (rk.rank != ri or self.device.gfxTarget(rk.dev_idx) != hal.parseGfxTarget("gfx1030") or
                rk.w.quant_mode != .fitq2 or rk.w.fitq2_pager == null or !rk.w.fitq2_pager.?.canUsePrefillDualStage() or
                self.rank_dspark_taps_va[ri] == 0) return null;
            var owner: ?usize = null;
            for (rk.w.layers, 0..) |lay, li| {
                if (li >= 20 and lay.engram != null) return null;
                if (lay.is_index_source) owner = lay.index_source_slot;
                if (lay.index_source_slot) |idx| if (owner != idx) return null;
            }
        }
        var state: MixedTail = .{ .rows = @intCast(item.tokens.len), .pos = item.pos, .window = item.kv.window_va };
        var transfer = false;
        defer if (!transfer) state.release(self.device);
        for (self.ranks, 0..) |*rk, ri| {
            state.arenas[ri] = VramArena.init(self.device, rk.dev_idx, TailStore.bytes(state.rows), .device_cached) catch return null;
            state.count += 1;
            state.stores[ri] = try TailStore.allocate(&state.arenas[ri], state.rows);
        }
        state.swap(self.ranks);
        {
            defer state.swap(self.ranks);
            // No clearing of late KV windows. This is a partial forward of
            // the same chunk. Engram and token history advance just once.
            _ = try self.forwardPrefixOrStep(item.kv, item.tokens, item.pos, item.ngram, false, null, null, false, 20);
        }
        transfer = true;
        return state;
    }

    pub fn resumeMixed(self: *Runner, saved: *MixedTail, item: TailInput) !u32 {
        if (!saved.matches(item.pos, item.tokens.len, item.kv.window_va) or
            self.ranks.len != 4 or self.tail_pass != null or self.fitq2_taper) return error.InvalidMixedTail;
        saved.swap(self.ranks);
        defer saved.swap(self.ranks);
        errdefer {
            self.syncAll() catch {};
            for (self.ranks) |*rk| rk.w.fitq2_pager.?.drainPrefillColdStage(rk.q) catch {};
        }
        try self.runForwardImpl(item.kv, item.tokens, item.pos, null, true, false, false, 0, null, false, null, null, true, true, null, .{}, false);
        try self.syncAll();
        for (self.ranks) |*rk| try rk.w.fitq2_pager.?.drainPrefillColdStage(rk.q);
        const rk0 = &self.ranks[0];
        var greedy: u32 = 0;
        try rk0.scratch_arena.copyOut(self.device, std.mem.asBytes(&greedy), .{ .va = rk0.next_tok_s.va, .offset = rk0.next_tok_s.offset, .size = 4 });
        return greedy;
    }

    fn canEndAtKeys(self: *const Runner, kv: *const KvState) bool {
        if (!self.fitq2_prefix_kv_only or self.ranks.len != 4 or self.is_metal or
            self.prof_phases or self.prof_prefill or self.fitq_trace != null or self.fitq2_taper or
            kv.window_cap != 128 or kv.main_kv_is_i8 or kv.kv_ring_active or kv.n_ranks != 4) return false;
        const mc = &self.ranks[0].w.mc;
        if (mc.num_hidden_layers != 40 or mc.candidate_source_layer_id != 20 or mc.head_dim != 512 or
            mc.sliding_window_size != 128 or mc.hidden_size != 5120) return false;
        for (self.ranks) |*rk| {
            if (self.device.gfxTarget(rk.dev_idx) != hal.parseGfxTarget("gfx1030") or
                rk.w.quant_mode != .fitq2 or !rk.w.layers[20].is_kv_source or
                !rk.w.layers[20].is_index_source or rk.w.layers[20].compress_ratio == 0) return false;
            for (rk.w.layers[21..]) |layer| if (layer.is_kv_source or layer.engram != null) return false;
        }
        return true;
    }

    const PrefillCopies = struct {
        const Entry = struct { signal: hal.Signal, bytes: u64, sdma: bool };
        entries: [4][40]Entry = undefined,

        fn begin(self: *PrefillCopies, rn: *Runner, li: usize) !void {
            if (rn.ranks.len != 4 or li >= 40) return error.InvalidTraceConfig;
            for (rn.ranks, 0..) |*rk, ri| {
                const pager = rk.w.fitq2_pager.?;
                const core = &pager.core;
                if (li == 0) if (core.q_copy) |q| rn.device.setQueueProfiling(q, true);
                const before = core.dual_stage_bytes_h2d;
                const sdma = core.dual_stage_sdma_transfers;
                try pager.beginPrefillColdStage(li);
                if (core.dual_stage_bytes_h2d <= before) return error.InvalidTraceConfig;
                self.entries[ri][li] = .{
                    .signal = core.dual_stage_ready_sig[li & 1] orelse return error.InvalidTraceConfig,
                    .bytes = core.dual_stage_bytes_h2d - before,
                    .sdma = core.dual_stage_sdma_transfers != sdma,
                };
            }
        }

        // The pager owns all ready signals until drain. Read them only after
        // the final per-rank compute barrier has observed every staged bank.
        // 0..361 hold phase boundaries. These two queue-local markers
        // bracket the compute dependency, including packet overhead, even
        // when SDMA completion signals have no profiling timestamps.
        fn waitMark(rn: *Runner, ri: usize, li: usize, after: bool) *hal.Signal {
            const index = FitqTrace.prefill_marks + li * 2 + @as(usize, @intFromBool(after));
            return if (ri == 0) &rn.prof_ts_sigs[index] else &rn.prof_other_rank_sigs[(ri - 1) * rn.prof_ts_sigs.len + index];
        }

        fn emit(self: *const PrefillCopies, rn: *Runner, ri: usize, pos: u32, layers: usize) void {
            for (self.entries[ri][0..layers], 0..) |*entry, li| {
                const ts = rn.device.readSignalTs(&entry.signal);
                const lo = if (rn.pf_options.fences) rn.device.readSignalTs(waitMark(rn, ri, li, false)).end_ts else 0;
                const hi = if (rn.pf_options.fences) rn.device.readSignalTs(waitMark(rn, ri, li, true)).end_ts else 0;
                std.debug.print("[fitq2-pf-copy] rank={d} pos={d} layer={d} bytes={d} sdma={} start={d} end={d} wait_lo={d} wait_hi={d}\n", .{ ri, pos, li, entry.bytes, entry.sdma, ts.start_ts, ts.end_ts, lo, hi });
            }
        }
    };

    // Owned by forwardPrefixOrStep. A successful submission transfers the
    // next worker to prefetch_eng. Keep the current one until joined.
    const NextEngram = struct {
        hint: EngramPrefetchHint,
        current: *bool,
        started: bool = false,
        layer: usize = 0,
        start: std.Io.Timestamp = undefined,

        fn launch(n: *NextEngram, rn: *Runner, kv: *KvState, buf: u3, layer: usize) !void {
            if (n.started or rn.prefetch_eng.active or buf > 1) return error.InvalidPrefetchState;
            const b: u1 = @intCast(buf);
            if (n.current.*) {
                rn.engram_async_slots[b].join();
                n.current.* = false;
            }
            n.start = std.Io.Timestamp.now(rn.io, .awake);
            n.layer = layer;
            try rn.startPrefetchEngram(kv, n.hint, b ^ 1);
            n.started = true;
        }
    };

    fn runForwardImpl(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        initial_pos: u32,
        parity_graph: ?*DecodeParityGraph,
        capture_dspark_taps: bool,
        want_all_logits: bool,
        save_verify_comp: bool,
        engram_buf_idx: u3,
        engram_async: ?*const AsyncEngramState,
        allow_engram_prelaunch: bool,
        batch_slots_opt: ?[]const BatchSlotRef,
        prefix_layers: ?usize,
        fitq2_stage: bool,
        resume_mixed: bool,
        pending: ?*NextEngram,
        steer_ctx: SteerStepCtx,
        capture_resid: bool,
    ) !void {
        return self.runForwardCore(
            kv,
            tokens,
            initial_pos,
            parity_graph,
            capture_dspark_taps,
            want_all_logits,
            save_verify_comp,
            engram_buf_idx,
            engram_async,
            allow_engram_prelaunch,
            batch_slots_opt,
            prefix_layers,
            fitq2_stage,
            resume_mixed,
            pending,
            steer_ctx,
            capture_resid,
            .full,
            0,
            self.ranks[0].w.mc.num_hidden_layers,
            true,
            true,
        );
    }

    fn runForwardCore(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        initial_pos: u32,
        parity_graph: ?*DecodeParityGraph,
        capture_dspark_taps: bool,
        want_all_logits: bool,
        save_verify_comp: bool,
        engram_buf_idx: u3,
        engram_async: ?*const AsyncEngramState,
        allow_engram_prelaunch: bool,
        batch_slots_opt: ?[]const BatchSlotRef,
        prefix_layers: ?usize,
        fitq2_stage: bool,
        resume_mixed: bool,
        pending: ?*NextEngram,
        steer_ctx: SteerStepCtx,
        capture_resid: bool,
        span_mode: SpanStepMode,
        layer_start: usize,
        layer_end: usize,
        manage_cold_stage: bool,
        run_head: bool,
    ) !void {
        // Its rows hold expert weights. Running on them would corrupt both.
        if (kv.lent) return error.KvContextIsLent;
        if (batch_slots_opt) |bs| for (bs) |ref| if (ref.kv.lent) return error.KvContextIsLent;
        var cur_seg: u8 = 0;
        var seg_splits: [2]usize = .{ 0, 0 };
        const mc = &self.ranks[0].w.mc;
        const total_rows: u32 = @intCast(tokens.len);
        var m_tokens = total_rows;
        var start_pos = initial_pos;
        var dropped: u32 = 0;
        const taper = span_mode == .full and self.fitq2_taper and parity_graph == null and prefix_layers == null and batch_slots_opt == null and
            !want_all_logits and !save_verify_comp and capture_dspark_taps and self.ranks.len == 4 and !self.is_metal and
            total_rows >= 2688 and total_rows <= 4096 and mc.num_hidden_layers == 40 and mc.sliding_window_size == 128;

        const h = mc.hidden_size;
        const hc: u32 = @max(mc.hc_count, 4);
        const head_dim = mc.head_dim;
        const q_rank = mc.q_lora_rank;
        const o_rank = mc.o_lora_rank;
        const idx_heads = mc.indexer_n_heads;
        const idx_dim = mc.indexer_head_dim;
        const idx_topk = mc.indexer_budget;
        const tk = mc.num_experts_per_tok;
        const ne = mc.n_routed_experts;
        const eps = mc.rms_norm_eps;
        const null_graph: ?aql_graph.AqlGraph = null;

        const res_f32: u32 = 1;
        const res_elem_bytes: u64 = 4;
        const tail_step = self.tail_pass;
        if (span_mode == .full and tail_step == null and !resume_mixed) for (self.ranks) |*rk| {
            try self.sub(rk, rk.k.embed_gather, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EmbedArgs{
                .ids_va = rk.ids_s.va,
                .embed_va = rk.w.embed_va,
                .out_va = rk.res_va,
                .m_tokens = m_tokens,
                .hidden = h,
                .stream_count = hc,
                .embed_is_bf16 = @intFromBool(rk.w.embed_is_bf16),
                .out_is_f32 = res_f32,
                .pad0 = 0,
            });
        };

        var has_prev = layer_start != 0 or tail_step != null or resume_mixed;
        var cand_sharded_for_chunk = if (tail_step) |part| part.layer > 20 else false;
        const joint_profile = self.fitq2_joint_profile and batch_slots_opt != null and m_tokens <= 24 and self.prof_ts_sigs.len != 0 and self.prof_decode_remaining > 0;
        const single_profile = self.fitq_trace != null and batch_slots_opt == null and
            m_tokens > 0 and m_tokens <= 8 and self.prof_decode_remaining > 0;
        const decode_profile = parity_graph == null and (joint_profile or single_profile or self.sampleDecode(m_tokens, start_pos));
        if (self.fitq_trace != null and (!decode_profile or (!joint_profile and !single_profile) or self.ranks.len != 4 or mc.num_hidden_layers != 40)) return error.InvalidTraceConfig;
        if (decode_profile) self.prof_decode_remaining -= 1;
        const all_ranks_prefill = span_mode == .full and self.prof_other_rank_sigs.len > 0 and self.prof_prefill and
            parity_graph == null and ((self.fitq2_pf_detail and m_tokens >= 16) or
            (!self.prof_prefill_all_ranks_sampled and m_tokens >= 256));
        if (all_ranks_prefill) self.prof_prefill_all_ranks_sampled = true;
        const all_ranks = all_ranks_prefill or (decode_profile and self.prof_other_rank_sigs.len > 0);
        const do_prof = span_mode == .full and ((decode_profile and self.fitq_trace == null) or (self.prof_phases and (parity_graph == null) and (m_tokens <= 8 or m_tokens >= 256)) or
            (self.prof_prefill and (parity_graph == null) and m_tokens >= 16));
        const use_gpu_ts = do_prof and (!self.is_metal and self.device.vtable.readSignalTs != null and self.prof_ts_sigs.len > 1);
        var ts_len: usize = 0;
        var p_acc: [PROF_BUCKET_COUNT]f64 = @splat(0.0);
        var local_marks: [4]usize = @splat(0);
        const profTick = struct {
            // QKV and MLA are submitted inside the rank loop. A barrier
            // submitted to every queue at rank zero precedes peer work.
            fn local(r: *Runner, ri: usize, bucket: u8, marks: *[4]usize, n_ts: *usize) !void {
                if (ri == 0) {
                    if (n_ts.* >= r.prof_ts_sigs.len) return error.InvalidTraceConfig;
                    marks[bucket] = n_ts.*;
                    try r.markPhase(n_ts.*, bucket, false);
                    n_ts.* += 1;
                } else {
                    const slot = marks[bucket];
                    if (slot == 0 or slot >= n_ts.* or r.prof_ts_buckets[slot] != bucket) return error.InvalidTraceConfig;
                    const sig = &r.prof_other_rank_sigs[(ri - 1) * r.prof_ts_sigs.len + slot];
                    try r.device.submitBarrierEx(r.ranks[ri].q, &.{}, sig, .{ .flush_doorbell = false });
                }
            }

            fn tick(r: *const Runner, acc: *[PROF_BUCKET_COUNT]f64, idx: usize, t_prev: *std.Io.Timestamp, gpu_ts: bool, all: bool, n_ts: *usize) !void {
                if (gpu_ts) {
                    if (n_ts.* < r.prof_ts_sigs.len) {
                        const slot = n_ts.*;
                        try @constCast(r).markPhase(slot, @intCast(idx), all);
                        n_ts.* = slot + 1;
                    }
                    return;
                }
                if (r.ranks.len > 1) {
                    try @constCast(r).syncAll();
                } else {
                    const rk0_p = &r.ranks[0];
                    try r.device.submitBarrier(rk0_p.q, &.{}, rk0_p.sig_ptr);
                    try r.device.waitSignal(rk0_p.q, rk0_p.sig_ptr, 60_000_000_000);
                }
                const now = std.Io.Timestamp.now(r.io, .awake);
                acc[idx] += @as(f64, @floatFromInt(t_prev.durationTo(now).nanoseconds)) / 1.0e6;
                t_prev.* = now;
            }
        };
        const pager_stats_before: ?expert_pager.MoeOffloadStats = if (do_prof) blk_ps: {
            if (self.ranks[0].w.fitq2_pager) |p| break :blk_ps p.snapshotStats();
            if (self.ranks[0].w.expert_pager) |p| break :blk_ps p.stats;
            break :blk_ps null;
        } else null;
        var t_ph = std.Io.Timestamp.now(self.io, .awake);
        if (do_prof) {
            if (use_gpu_ts) {
                try self.device.submitBarrierEx(self.ranks[0].q, &.{}, &self.prof_ts_sigs[0], .{ .flush_doorbell = false });
                self.prof_ts_buckets[0] = 0xFF;
                ts_len = 1;
            } else if (self.ranks.len > 1) {
                try @constCast(self).syncAll();
                t_ph = std.Io.Timestamp.now(self.io, .awake);
            } else {
                const rk0_p = &self.ranks[0];
                try self.device.submitBarrier(rk0_p.q, &.{}, rk0_p.sig_ptr);
                try self.device.waitSignal(rk0_p.q, rk0_p.sig_ptr, 60_000_000_000);
                t_ph = std.Io.Timestamp.now(self.io, .awake);
            }
        }
        var cur_gates_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var cur_prev_gates_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (self.ranks, 0..) |*rk, ri| {
            cur_gates_vas[ri] = rk.gates_va;
            cur_prev_gates_vas[ri] = rk.prev_gates_va;
        }
        var engram_wkv_prelaunched_li: ?usize = null;
        var prev_attn_norm_fused = false;
        var ep_sample_toks: u32 = 0;
        if (parity_graph == null and span_mode == .full) {
            if (self.expert_profile_sampler) |*ep| {
                if (ep.shouldSample(m_tokens, batch_slots_opt != null, save_verify_comp)) |phase| {
                    ep_sample_toks = @min(m_tokens, ExpertProfileSampler.max_sample_tokens);
                    ep.pending_valid = true;
                    ep.pending_phase = phase;
                    ep.pending_tok_sample = ep_sample_toks;
                }
            }
        }
        const layer_first: usize = if (tail_step) |part| part.layer else if (resume_mixed) 20 else layer_start;
        const layer_count = if (tail_step != null) layer_first + 1 else prefix_layers orelse layer_end;
        // The shortened prompt path has no consumer for the last owner's
        // attention or FFN output. Keep the causal KV state and its window.
        // A paired pass decides once for both lanes before staging either.
        const end_at_keys = if (tail_step) |part| part.kv_only and part.layer == 20 else prefix_layers == 21 and fitq2_stage and !do_prof and !resume_mixed and
            !capture_dspark_taps and !save_verify_comp and !want_all_logits and
            parity_graph == null and batch_slots_opt == null and self.canEndAtKeys(kv);
        const staged_layers = if (end_at_keys) layer_count - 1 else layer_count;
        defer if (dropped != 0) {
            for (self.ranks) |*rk| rk.res_va -= @as(u64, dropped) * hc * h * res_elem_bytes;
        };
        if (taper and tail_step == null) std.debug.print("[fitq2-taper] rows={d} last={d}\n", .{ total_rows, total_rows - taperDrop(total_rows, 39) });
        const capture_copies = self.fitq2_pf_detail and all_ranks_prefill and use_gpu_ts and fitq2_stage and
            tail_step == null and layer_first == 0 and layer_count <= 40;
        const mark_waits = capture_copies and self.pf_options.fences;
        if (mark_waits and (self.prof_ts_sigs.len < 442 or self.prof_other_rank_sigs.len < self.prof_ts_sigs.len * 3))
            return error.InvalidTraceConfig;
        var staged_profile: PrefillCopies = undefined;
        if (manage_cold_stage and fitq2_stage and tail_step == null) {
            if (capture_copies) {
                try staged_profile.begin(self, layer_first);
            } else for (self.ranks) |*rk| try rk.w.fitq2_pager.?.beginPrefillColdStage(layer_first);
        }
        for (layer_first..layer_count) |li| {
            const recording = if (self.fitq_trace) |t| blk: {
                const span = FitqTrace.range(t.turn);
                break :blk li >= span[0] and li < span[1];
            } else false;
            if (recording) self.fitq_trace.?.bind(self.device, self.ranks, true);
            defer if (recording) self.fitq_trace.?.bind(self.device, self.ranks, false);
            // Do not stall GPU submission for an unfinished host gather.
            // Row IDs and projection buffers for the two workers are disjoint.
            if (pending) |n| {
                if (self.pf_options.early and !n.started and li >= 2) {
                    const worker = &self.engram_async_slots[engram_buf_idx];
                    const count = worker.er.layout.n_layers;
                    if (count > 0 and worker.ready[count - 1].load(.acquire) and worker.errors[count - 1] == null)
                        try n.launch(self, kv, engram_buf_idx, li);
                }
            }
            const l_u32: u32 = @intCast(li);
            if (taper and li >= 21) {
                const drop = taperDrop(total_rows, li);
                const advance: u64 = drop - dropped;
                for (self.ranks, 0..) |*rk, ri| {
                    rk.res_va += advance * hc * h * res_elem_bytes;
                    cur_gates_vas[ri] += advance * mhc_gates_cols * 4;
                    cur_prev_gates_vas[ri] += advance * mhc_gates_cols * 4;
                }
                dropped = drop;
                m_tokens = total_rows - drop;
                start_pos = initial_pos + drop;
            }
            if (manage_cold_stage and fitq2_stage and tail_step == null and li + 1 < staged_layers) {
                if (capture_copies) {
                    try staged_profile.begin(self, li + 1);
                } else for (self.ranks) |*rk| try rk.w.fitq2_pager.?.beginPrefillColdStage(li + 1);
            }
            var cold_routes: [abi.HIX2_TP_MAX_WORLD]?u64 = @splat(null);
            var staged_banks: [abi.HIX2_TP_MAX_WORLD]?fitq2_experts.Bank = @splat(null);
            const pairs = m_tokens * tk;
            if (span_mode != .phase_b) {
                // Non-blocking pre-launch of upcoming Engram dequant + sharded wkv once NVMe pread finishes.
                // Keeps allGatherRowsF16Async and engram_gate_k strictly at the Engram layer itself.
                if (engram_wkv_prelaunched_li == null and allow_engram_prelaunch and !self.is_metal and !self.rcfg.allow_no_engram and self.ranks[0].w.layers[li].engram == null) {
                    prelaunch: {
                        var cand_opt: ?usize = null;
                        for (li + 1..mc.num_hidden_layers) |cli| {
                            if (self.ranks[0].w.layers[cli].engram != null) {
                                cand_opt = cli;
                                break;
                            }
                        }
                        const cand_li = cand_opt orelse break :prelaunch;
                        const el0_p = self.ranks[0].w.layers[cand_li].engram.?;
                        if (engram_async) |ea_st| {
                            if (!ea_st.ready[el0_p.slot].load(.acquire) or ea_st.errors[el0_p.slot] != null) break :prelaunch;
                        }
                        if (!try self.launchEngramSdot4IslandAllRanks(cand_li, m_tokens, engram_buf_idx)) {
                            for (self.ranks) |*rk| {
                                const el = rk.w.layers[cand_li].engram.?;
                                try self.launchEngramWkv(rk, el, m_tokens, engram_buf_idx);
                            }
                        }
                        engram_wkv_prelaunched_li = cand_li;
                    }
                }
                // Hoist Engram across all ranks so wkv_sharded can all-gather cleanly before gate_add.
                if (!self.rcfg.allow_no_engram and self.ranks[0].w.layers[li].engram != null) {
                    const el0 = self.ranks[0].w.layers[li].engram.?;
                    const prelaunched_here = (engram_wkv_prelaunched_li == li);
                    if (prelaunched_here) engram_wkv_prelaunched_li = null;
                    if (!prelaunched_here) {
                        for (self.ranks, 0..) |*rk, ri| {
                            const el = rk.w.layers[li].engram.?;
                            if (parity_graph) |pg| {
                                if (self.ranks.len == 1 and ri == 0 and cur_seg < 2) {
                                    const dg0 = &pg.ranks[0];
                                    const next_seg: u8 = cur_seg + 1;
                                    seg_splits[next_seg - 1] = dg0.patches.items.len;
                                    try self.device.endGraphCapture(rk.q);
                                    dg0.segs[next_seg] = try aql_graph.AqlGraph.init(self.allocator, self.device, rk.dev_idx, if (next_seg == 2) 512 * 1024 else 256 * 1024);
                                    cur_seg = next_seg;
                                    try self.device.beginGraphCapture(rk.q, &(dg0.segs[cur_seg].?));
                                }
                                if (el.slot < 32) {
                                    pg.ranks[ri].seg_slot_masks[if (ri == 0) cur_seg else 0] |= (@as(u32, 1) << @intCast(el.slot));
                                }
                            } else if (engram_async) |ea_st| {
                                if (ri == 0) {
                                    for (self.ranks) |*pending_rank| self.device.flushQueue(pending_rank.q);
                                    if (self.pair_schedule) |p| {
                                        if (p.trace) {
                                            const begin = std.Io.Timestamp.now(self.io, .awake);
                                            defer p.ready[engram_buf_idx] += PairSchedule.elapsed(self, begin);
                                            try ea_st.waitSlot(el.slot);
                                        } else try ea_st.waitSlot(el.slot);
                                    } else try ea_st.waitSlot(el.slot);
                                }
                            }
                        }
                        if (!try self.launchEngramSdot4IslandAllRanks(li, m_tokens, engram_buf_idx)) {
                            for (self.ranks) |*rk| {
                                const el = rk.w.layers[li].engram.?;
                                try self.launchEngramWkv(rk, el, m_tokens, engram_buf_idx);
                            }
                        }
                    }
                    if (el0.wkv_sharded and self.ranks.len > 1) {
                        const w = self.ranks.len;
                        var in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
                        var out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
                        for (0..w) |ri| {
                            in_vas[ri] = self.ranks[ri].engram_kv_shard_va;
                            out_vas[ri] = self.ranks[ri].engram_kv_va;
                        }
                        const rows = el0.wkv.rows();
                        if (el0.wkv == .mxfp and !self.is_metal and m_tokens >= 64) {
                            self.tp_group.?.allGatherRowsI8WireF16Async(in_vas[0..w], out_vas[0..w], m_tokens, rows, self.tp_queues[0..w]) catch |err| switch (err) {
                                error.UnsupportedTopology => try self.tp_group.?.allGatherRowsF16Async(in_vas[0..w], out_vas[0..w], m_tokens, rows, self.tp_queues[0..w]),
                                else => return err,
                            };
                        } else {
                            try self.tp_group.?.allGatherRowsF16Async(in_vas[0..w], out_vas[0..w], m_tokens, rows, self.tp_queues[0..w]);
                        }
                    }
                    for (self.ranks) |*rk| {
                        const el = rk.w.layers[li].engram.?;
                        try self.sub(rk, rk.engram_gate_k.?, .{ m_tokens, hc, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EngramGateArgs{
                            .res_va = rk.res_va,
                            .kv_va = rk.engram_kv_va,
                            .qk_weight_va = el.qk_weight_va,
                            .token_mask_va = 0,
                            .m_tokens = m_tokens,
                            .hc_mult = hc,
                            .hidden = h,
                            .res_is_f32 = res_f32,
                            .rms_eps = eps,
                            .clamp_value = 1e-6,
                            .inv_sqrt_dim = 1.0 / @sqrt(@as(f32, @floatFromInt(h))),
                            .pad1 = 0,
                        });
                    }
                }
                const shard_mhc_attn = shouldShardMhcGates(
                    self.is_metal,
                    self.ranks.len,
                    self.tp_group != null,
                    parity_graph != null,
                    m_tokens,
                    self.ranks[0].mhc_gates_shard_va != 0,
                );
                if (shard_mhc_attn) {
                    if (do_prof) try profTick.tick(self, &p_acc, 0, &t_ph, use_gpu_ts, all_ranks, &ts_len);
                    _ = try self.submitShardedMhcGates(
                        li,
                        false,
                        false,
                        false,
                        cur_gates_vas[0..self.ranks.len],
                        cur_gates_vas[0..self.ranks.len],
                        m_tokens,
                        hc,
                        h,
                        eps,
                        res_f32,
                        mc.hc_sinkhorn_iters,
                        mc.hc_eps,
                    );
                }
                const attn_norm_prefused = prev_attn_norm_fused;
                prev_attn_norm_fused = false;
                for (self.ranks, 0..) |*rk, ri| {
                    const patches_out: ?*std.ArrayList(DecodePatch) = if (parity_graph) |pg| &pg.ranks[ri].patches else null;
                    const active_graph: *const ?aql_graph.AqlGraph = if (parity_graph) |pg| &pg.ranks[ri].segs[if (ri == 0) cur_seg else 0] else &null_graph;
                    const can_record_patch = (patches_out != null);
                    const lay = &rk.w.layers[li];
                    const plan = rk.w.tp_plan;
                    const n_heads_loc = plan.n_heads_local;
                    const cur_gates_va = cur_gates_vas[ri];
                    const cur_prev_gates_va = cur_prev_gates_vas[ri];
                    if (ri == 0 and (self.d7_prompt != 0 or batch_slots_opt != null) and self.d7_native != null and (li == 21 or li >= 37))
                        try self.d7RowsBatch(batch_slots_opt, "pre", li, start_pos, m_tokens, 81920, rk.scratch_arena.buf, rk.res_va);
                    if (capture_dspark_taps and self.rank_dspark_taps_va[ri] != 0) {
                        if (ds41_cfg.dsparkTargetSlotForLayer(mc, l_u32)) |tap_idx| {
                            const tap_rows: u32 = if (tail_step == null) m_tokens else 256;
                            const tap_offset: u64 = if (tail_step) |part| part.lane * 256 else dropped;
                            try self.sub(rk, rk.dspark_concat_taps_k.?, .{ tap_rows, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41DsparkTapsArgs{
                                .res_va = rk.res_va + @as(u64, m_tokens - tap_rows) * hc * h * res_elem_bytes,
                                .out_va = self.rank_dspark_taps_va[ri] + tap_offset * rk.w.mtp.?.n_taps * h * 4,
                                .m_tokens = tap_rows,
                                .hc_mult = hc,
                                .hidden = h,
                                .tap_idx = @intCast(tap_idx),
                                .n_taps = rk.w.mtp.?.n_taps,
                                .io_flags = (if (res_f32 != 0) @as(u32, 1) else 0) | 2,
                            });
                        }
                    }
                    const ratio = lay.compress_ratio;
                    if (do_prof and all_ranks_prefill and self.fitq2_pf_detail and !shard_mhc_attn) {
                        try profTick.local(self, ri, 0, &local_marks, &ts_len);
                    } else if (do_prof and ri == 0 and !shard_mhc_attn) try profTick.tick(self, &p_acc, 0, &t_ph, use_gpu_ts, all_ranks, &ts_len);
                    const compressed: u32 = if (ratio != 0) 1 else 0;
                    const rope_theta: f32 = if (ratio != 0) mc.compress_rope_theta else mc.rope_theta;
                    const orig_pos: u32 = if (ratio != 0) mc.rope_compress_orig_max_pos else 0;

                    // 1. Attention Delayed mHC gates + pre_mix + attn_norm (L3-resident token sub-chunks)
                    const mtl = rk.k.metal;
                    const use_p1_r25 = (mtl != null and m_tokens <= 8 and mtl.?.mhc_gates_p1_r25 != null);
                    const need_norm_i8 = (rk.w.quant_mode == .hi2_v6) and
                        ((lay.wq_a == .hi2v6) or (lay.wkv == .hi2v6) or
                            (lay.is_index_source and lay.indexer.?.weights_proj == .hi2v6) or
                            (lay.is_kv_source and (lay.compressor.?.wkv == .hi2v6 or (lay.compressor.?.wgate != null and lay.compressor.?.wgate.? == .hi2v6))));
                    const all_norm_hi2 = (lay.wq_a == .hi2v6) and (lay.wkv == .hi2v6) and
                        (!lay.is_index_source or lay.indexer.?.weights_proj == .hi2v6) and
                        (!lay.is_kv_source or (lay.compressor.?.wkv == .hi2v6 and (lay.compressor.?.wgate == null or lay.compressor.?.wgate.? == .hi2v6)));
                    const all_norm_i8 = (lay.wq_a == .i8_blk) and (lay.wkv == .i8_blk) and
                        (!lay.is_index_source or lay.indexer.?.weights_proj == .i8_blk) and
                        (!lay.is_kv_source or (lay.compressor.?.wkv == .i8_blk and (lay.compressor.?.wgate == null or lay.compressor.?.wgate.? == .i8_blk)));
                    const trellis_attn_norm_k: ?hal.KernelDesc = if (!self.is_metal and rk.w.quant_mode == .trellismx) rk.k.trellis_rmsnorm_quant_i8_row else null;
                    const attn_fused_norm_k: ?hal.KernelDesc = if (mtl) |m_k| m_k.ds41_rmsnorm_fwht_i8 else if (trellis_attn_norm_k != null) trellis_attn_norm_k else rk.k.ds41_rmsnorm_fwht_i8;
                    const attn_res_eb: u64 = if (res_f32 != 0) 4 else 2;
                    const attn_mhc_sub_cap: u32 = if (mtl != null) m_tokens else deriveMhcNormSubChunk(rk.arch_spec_v, m_tokens, hc, h, res_f32 != 0);
                    var attn_m0: u32 = 0;
                    while (attn_m0 < m_tokens) : (attn_m0 += attn_mhc_sub_cap) {
                        const sm: u32 = @min(attn_mhc_sub_cap, m_tokens - attn_m0);
                        const sub_res_va = rk.res_va + @as(u64, attn_m0) * hc * h * attn_res_eb;
                        const sub_gates_va = cur_gates_va + @as(u64, attn_m0) * 24 * 4;
                        const sub_prev_gates_va = cur_prev_gates_va + @as(u64, attn_m0) * 24 * 4;
                        const sub_layer_in_va = rk.layer_in_va + @as(u64, attn_m0) * h * attn_res_eb;
                        const sub_norm_va = rk.norm_out_va + @as(u64, attn_m0) * h * 2;
                        const sub_x_i8_va = rk.x_i8_va + @as(u64, attn_m0) * h;
                        const sub_x_sc_va = rk.x_sc_va + @as(u64, attn_m0) * 4;
                        const attn_mhc_args = abi.Hix2Ds41MhcGatesSplitArgs{
                            .res_va = sub_res_va,
                            .fn_va = lay.hc_attn.fn_va,
                            .base_va = lay.hc_attn.base_va,
                            .scale_va = lay.hc_attn.scale_va,
                            .part_va = rk.mhc_part_va,
                            .out_gates_va = sub_gates_va,
                            .m_tokens = sm,
                            .hidden = h,
                            .n_chunks = if (use_p1_r25) 8 else 64,
                            .sinkhorn_iters = mc.hc_sinkhorn_iters,
                            .hc_eps = mc.hc_eps,
                            .rms_eps = eps,
                            .res_is_f32 = res_f32,
                            .pad0 = 0,
                        };
                        const attn_fused_norm = (attn_fused_norm_k != null and (need_norm_i8 or trellis_attn_norm_k != null) and res_f32 != 0 and (trellis_attn_norm_k != null or rk.w.mc.hi2_rot_in <= 128) and (h & 127) == 0 and h <= 5120);
                        const attn_p1_pre_mix = (!shard_mhc_attn and !attn_fused_norm and !use_p1_r25 and !(mtl != null and sm >= 64 and mtl.?.mhc_gates_pf_nax != null and mtl.?.mhc_gates_pf_sq_p2 != null) and rk.k.mhc_gates_p1_pre_mix != null);
                        const pair_norm = attn_p1_pre_mix and !self.is_metal and
                            h == 5120 and (sm > 24 or util.env.fitq2_preset.active == .off or (sm >= 2 and self.fitq2_gate_norm)) and rk.k.gate_norm != null;
                        if (!shard_mhc_attn) {
                            if (mtl != null and sm >= 64 and mtl.?.mhc_gates_pf_nax != null and mtl.?.mhc_gates_pf_sq_p2 != null) {
                                try self.sub(rk, mtl.?.mhc_gates_pf_nax.?, .{ 1, (sm + 15) / 16, 1 }, .{ 128, 1, 1 }, attn_mhc_args);
                                try self.sub(rk, mtl.?.mhc_gates_pf_sq_p2.?, .{ sm, 1, 1 }, .{ 256, 1, 1 }, attn_mhc_args);
                            } else if (use_p1_r25) {
                                try self.sub(rk, mtl.?.mhc_gates_p1_r25.?, .{ sm, 25, 8 }, .{ 128, 1, 1 }, attn_mhc_args);
                                try self.sub(rk, rk.k.mhc_gates_p2, .{ sm, 1, 1 }, .{ 32, 1, 1 }, attn_mhc_args);
                            } else if (attn_p1_pre_mix) {
                                try self.sub(rk, rk.k.mhc_gates_p1_pre_mix.?, .{ sm, 64, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41MhcGatesPreMixArgs{
                                    .res_va = sub_res_va,
                                    .fn_va = lay.hc_attn.fn_va,
                                    .base_va = lay.hc_attn.base_va,
                                    .scale_va = lay.hc_attn.scale_va,
                                    .part_va = rk.mhc_part_va,
                                    .out_gates_va = sub_gates_va,
                                    .prev_gates_va = if (has_prev) sub_prev_gates_va else 0,
                                    .out_va = sub_layer_in_va,
                                    .m_tokens = sm,
                                    .hidden = h,
                                    .n_chunks = 64,
                                    .sinkhorn_iters = mc.hc_sinkhorn_iters,
                                    .hc_eps = mc.hc_eps,
                                    .rms_eps = eps,
                                    .has_prev = @intFromBool(has_prev),
                                    .io_flags = if (res_f32 != 0) 3 else 0,
                                });
                                if (!pair_norm) try self.sub(rk, rk.k.mhc_gates_p2, .{ sm, 1, 1 }, .{ 32, 1, 1 }, attn_mhc_args);
                            } else {
                                try self.submitMhcGatesP1AndP2(rk, sm, attn_mhc_args);
                            }
                        }

                        // 2. Fused mhc_pre_mix + rmsnorm + fwht_quant
                        if (attn_fused_norm) {
                            try self.sub(rk, attn_fused_norm_k.?, .{ sm, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormFwhtArgs{
                                .x_va = sub_res_va,
                                .w_va = lay.attn_norm_va,
                                .out_f16_va = if (all_norm_hi2 or (trellis_attn_norm_k != null and all_norm_i8)) 0 else sub_norm_va,
                                .out_i8_va = sub_x_i8_va,
                                .out_sc_va = sub_x_sc_va,
                                .prev_gates_va = if (has_prev) sub_prev_gates_va else 0,
                                .m_tokens = sm,
                                .hidden = h,
                                .in_stride = 4 * h,
                                .w_is_bf16 = @intFromBool(lay.attn_norm_is_bf16),
                                .in_is_f32 = 2,
                                .rot_in = if (trellis_attn_norm_k != null) 0 else rk.w.mc.hi2_rot_in,
                                .col_off = 0,
                                .seed = if (trellis_attn_norm_k != null) 0 else rk.w.mc.hi2_col_seed,
                                .eps = eps,
                                .has_prev = @intFromBool(has_prev),
                            });
                        } else {
                            if (attn_norm_prefused) {
                                // Already fused into previous layer's mhc_combine_collapse.
                            } else if (!attn_p1_pre_mix and !self.is_metal and res_f32 != 0 and h == 5120) {
                                try self.sub(rk, rk.k.mhc_collapse, .{ sm, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCollapseArgs{
                                    .res_va = sub_res_va,
                                    .prev_gates_va = if (has_prev) sub_prev_gates_va else 0,
                                    .norm_w_va = lay.attn_norm_va,
                                    .out_va = sub_norm_va,
                                    .m_tokens = sm,
                                    .hidden = h,
                                    .has_prev = @intFromBool(has_prev),
                                    .w_is_bf16 = @intFromBool(lay.attn_norm_is_bf16),
                                    .rms_eps = eps,
                                    .res_is_f32 = res_f32,
                                });
                            } else {
                                if (!attn_p1_pre_mix) {
                                    const mhc_gy = if (self.is_metal) (h + 255) / 256 else (h + 1023) / 1024;
                                    try self.sub(rk, rk.k.mhc_pre_mix, .{ sm, mhc_gy, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
                                        .res_va = sub_res_va,
                                        .prev_gates_va = if (has_prev) sub_prev_gates_va else 0,
                                        .out_va = sub_layer_in_va,
                                        .m_tokens = sm,
                                        .hidden = h,
                                        .has_prev = @intFromBool(has_prev),
                                        .io_flags = if (res_f32 != 0) 3 else 0,
                                    });
                                }
                                const norm_args = abi.Hix2Ds41RmsNormArgs{
                                    .x_va = sub_layer_in_va,
                                    .w_va = lay.attn_norm_va,
                                    .out_va = sub_norm_va,
                                    .m_tokens = sm,
                                    .hidden = h,
                                    .in_stride = h,
                                    .out_stride = h,
                                    .w_is_bf16 = @intFromBool(lay.attn_norm_is_bf16),
                                    .in_is_f32 = res_f32,
                                    .out_is_f32 = 0,
                                    .eps = eps,
                                };
                                if (pair_norm) {
                                    try self.submitGateNorm(rk, GateNormArgs{
                                        .gates = attn_mhc_args,
                                        .norm = norm_args,
                                    }, self.fitq2_check_index and (li == 2 or li == 20 or li == 39));
                                } else {
                                    try self.sub(rk, rk.k.rmsnorm, .{ sm, 1, 1 }, .{ 256, 1, 1 }, norm_args);
                                }
                            }
                            try self.quantizeAct(rk, sub_norm_va, sm, h, sub_x_i8_va, sub_x_sc_va);
                        }
                    }

                    const qkv_p8_ok = (mtl != null and m_tokens == 1 and self.m1_kernel_override != 1 and mtl.?.v6_gemv_qkv_p8_r4 != null and
                        lay.wq_a == .hi2v6 and lay.wkv == .hi2v6 and
                        (lay.wq_a.hi2v6.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
                        (lay.wkv.hi2v6.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
                        lay.wq_a.hi2v6.desc.uniform_cid == 23 and lay.wkv.hi2v6.desc.uniform_cid == 23 and
                        lay.wq_a.hi2v6.desc.blk_k == 0 and lay.wkv.hi2v6.desc.blk_k == 0 and
                        (lay.wq_a.hi2v6.desc.r_total & 3) == 0 and (lay.wkv.hi2v6.desc.r_total & 3) == 0 and
                        (!lay.is_index_source or (lay.indexer.?.weights_proj == .hi2v6 and
                            (lay.indexer.?.weights_proj.hi2v6.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
                            lay.indexer.?.weights_proj.hi2v6.desc.uniform_cid == 23 and
                            lay.indexer.?.weights_proj.hi2v6.desc.blk_k == 0 and
                            (lay.indexer.?.weights_proj.hi2v6.desc.r_total & 3) == 0)));
                    const isSlotOrP8Soa = struct {
                        fn ok(mat: weights_mod.Ds41Mat) bool {
                            if (mat != .hi2v6) return false;
                            const d = mat.hi2v6.desc;
                            if ((d.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0) return false;
                            if ((d.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0) return false;
                            if (d.blk_k != 0 or d.blk_scale_va != 0) return false;
                            if (d.uniform_cid == 23) return (d.k_cols & 15) == 0;
                            const cid = d.uniform_cid;
                            return cid >= 0 and cid < 39 and d.n_words <= 32 and
                                (cid == 1 or cid == 2 or cid == 5 or cid == 6 or cid == 17 or cid == 33 or cid == 38);
                        }
                    }.ok;
                    const qkv_coal_ok = (mtl != null and !qkv_p8_ok and m_tokens == 1 and
                        mtl.?.v6_gemv_qkv_soa_coal != null and
                        lay.wq_a == .hi2v6 and self.isSoaCoalDesc(lay.wq_a.hi2v6.desc) and
                        lay.wkv == .hi2v6 and self.isSoaCoalDesc(lay.wkv.hi2v6.desc) and
                        (!lay.is_index_source or (lay.indexer.?.weights_proj == .hi2v6 and self.isSoaCoalDesc(lay.indexer.?.weights_proj.hi2v6.desc))));
                    const qkv_soa_ok = (mtl != null and !qkv_p8_ok and !qkv_coal_ok and self.is_metal and m_tokens == 1 and self.m1_kernel_override != 1 and
                        mtl.?.v6_gemv_qkv_soa_h4 != null and
                        isSlotOrP8Soa(lay.wq_a) and isSlotOrP8Soa(lay.wkv) and
                        (!lay.is_index_source or isSlotOrP8Soa(lay.indexer.?.weights_proj)));
                    var fitq2_comp_batched = false;
                    if (qkv_p8_ok) {
                        const rq = lay.wq_a.hi2v6.desc.r_total;
                        const rkv_rows = lay.wkv.hi2v6.desc.r_total;
                        const ridx = if (lay.is_index_source) lay.indexer.?.weights_proj.hi2v6.desc.r_total else 0;
                        try self.sub(rk, mtl.?.v6_gemv_qkv_p8_r4.?, .{ (rq + rkv_rows + ridx + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2V6QkvP8Args{
                            .x_i8_va = rk.x_i8_va,
                            .x_sc_va = rk.x_sc_va,
                            .wq_desc_va = lay.wq_a.hi2v6.desc_va,
                            .wkv_desc_va = lay.wkv.hi2v6.desc_va,
                            .widx_desc_va = if (lay.is_index_source) lay.indexer.?.weights_proj.hi2v6.desc_va else 0,
                            .out_q_va = rk.qr_va,
                            .out_kv_va = rk.kv_va,
                            .out_idx_va = rk.w_idx_va,
                            .r_q = rq,
                            .r_kv = rkv_rows,
                            .r_idx = ridx,
                            .pad0 = 0,
                        });
                    } else if (qkv_coal_ok or qkv_soa_ok) {
                        const rq = lay.wq_a.hi2v6.desc.r_total;
                        const rkv_rows = lay.wkv.hi2v6.desc.r_total;
                        const ridx = if (lay.is_index_source) lay.indexer.?.weights_proj.hi2v6.desc.r_total else 0;
                        const gx = (rq + 15) / 16 + (rkv_rows + 15) / 16 + (ridx + 15) / 16;
                        const qkv_k = if (qkv_coal_ok) mtl.?.v6_gemv_qkv_soa_coal.? else mtl.?.v6_gemv_qkv_soa_h4.?;
                        try self.sub(rk, qkv_k, .{ gx, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2V6QkvP8Args{
                            .x_i8_va = rk.x_i8_va,
                            .x_sc_va = rk.x_sc_va,
                            .wq_desc_va = lay.wq_a.hi2v6.desc_va,
                            .wkv_desc_va = lay.wkv.hi2v6.desc_va,
                            .widx_desc_va = if (lay.is_index_source) lay.indexer.?.weights_proj.hi2v6.desc_va else 0,
                            .out_q_va = rk.qr_va,
                            .out_kv_va = rk.kv_va,
                            .out_idx_va = rk.w_idx_va,
                            .r_q = rq,
                            .r_kv = rkv_rows,
                            .r_idx = ridx,
                            .pad0 = 0,
                        });
                    } else if (!self.is_metal and lay.wq_a == .fitq2 and lay.wkv == .fitq2 and rk.dense_fitq2 != null) {
                        // Share 1 quant_a8_blk128 and overlap independent FITQ2 projections reading rk.norm_out_va.
                        const st = &rk.dense_fitq2.?;
                        const Entry = struct { proj: fitq2_projection.Projection, out_va: u64 };
                        var shared_buf: [5]Entry = undefined;
                        var shared_n: usize = 0;
                        var extra_buf: [4]Entry = undefined;
                        var extra_n: usize = 0;
                        const ref = lay.wq_a.fitq2;
                        const canShareQ = struct {
                            fn ok(a: fitq2_projection.Projection, b: fitq2_projection.Projection) bool {
                                return a.desc.k_cols == b.desc.k_cols and
                                    a.desc.rot_in == b.desc.rot_in and
                                    a.desc.sign_in_va == b.desc.sign_in_va;
                            }
                        }.ok;
                        shared_buf[shared_n] = .{ .proj = ref, .out_va = rk.qr_va };
                        shared_n += 1;
                        if (canShareQ(lay.wkv.fitq2, ref)) {
                            shared_buf[shared_n] = .{ .proj = lay.wkv.fitq2, .out_va = rk.kv_va };
                            shared_n += 1;
                        } else {
                            extra_buf[extra_n] = .{ .proj = lay.wkv.fitq2, .out_va = rk.kv_va };
                            extra_n += 1;
                        }
                        if (lay.is_index_source) {
                            const wp = lay.indexer.?.weights_proj;
                            if (wp == .fitq2 and canShareQ(wp.fitq2, ref)) {
                                shared_buf[shared_n] = .{ .proj = wp.fitq2, .out_va = rk.w_idx_va };
                                shared_n += 1;
                            } else if (wp == .fitq2) {
                                extra_buf[extra_n] = .{ .proj = wp.fitq2, .out_va = rk.w_idx_va };
                                extra_n += 1;
                            } else {
                                try self.submitMat(rk, wp, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.w_idx_va);
                            }
                        }
                        if (lay.is_kv_source) {
                            const comp = lay.compressor.?;
                            const c_ok = comp.wkv == .fitq2 and (ratio <= 1 or comp.wgate.? == .fitq2);
                            if (c_ok) {
                                fitq2_comp_batched = true;
                                if (canShareQ(comp.wkv.fitq2, ref)) {
                                    shared_buf[shared_n] = .{ .proj = comp.wkv.fitq2, .out_va = rk.comp_kv_tmp_va };
                                    shared_n += 1;
                                } else {
                                    extra_buf[extra_n] = .{ .proj = comp.wkv.fitq2, .out_va = rk.comp_kv_tmp_va };
                                    extra_n += 1;
                                }
                                if (ratio > 1) {
                                    if (canShareQ(comp.wgate.?.fitq2, ref)) {
                                        shared_buf[shared_n] = .{ .proj = comp.wgate.?.fitq2, .out_va = rk.comp_gate_tmp_va };
                                        shared_n += 1;
                                    } else {
                                        extra_buf[extra_n] = .{ .proj = comp.wgate.?.fitq2, .out_va = rk.comp_gate_tmp_va };
                                        extra_n += 1;
                                    }
                                }
                            }
                        }
                        var q_proj = ref;
                        q_proj.prefill = self.fitq2_prefill;
                        try q_proj.submitQuant(self.device, rk.q, &st.kernels, st.scratch, rk.norm_out_va, ref.desc.k_cols, m_tokens, .{ .flush_doorbell = false });
                        const overlap_dense = (m_tokens < fitq2_twopass.DEFAULT_MIN_M or !st.kernels.has_twopass or st.twopass_va == 0);
                        var fused_unrot_flags: [6]bool = @splat(false);
                        for (shared_buf[0..shared_n], 0..) |item, idx| {
                            const p = self.configureFitq2Proj(rk, item.proj);
                            fused_unrot_flags[idx] = try p.submitMatmulOrTwoPass(self.device, rk.q, &st.kernels, st.scratch, item.out_va, p.desc.r_total, m_tokens, p.desc.rot_out > 1, .{ .flush_doorbell = false, .barrier = (idx == 0 or !overlap_dense) });
                        }
                        var first_u = true;
                        for (shared_buf[0..shared_n], 0..) |item, idx| {
                            if (item.proj.desc.rot_out <= 1 or fused_unrot_flags[idx]) continue;
                            var p = item.proj;
                            p.prefill = self.fitq2_prefill;
                            try p.submitUnrot(self.device, rk.q, &st.kernels, item.out_va, p.desc.r_total, m_tokens, .{ .flush_doorbell = false, .barrier = first_u });
                            first_u = false;
                        }
                        for (extra_buf[0..extra_n]) |item| {
                            try self.submitFitq2Dense(rk, item.proj, &st.kernels, st.scratch, rk.norm_out_va, item.proj.desc.k_cols, item.out_va, item.proj.desc.r_total, m_tokens);
                        }
                    } else {
                        if (!try self.tryPairIssue(rk, lay.wq_a, lay.wkv, rk.norm_out_va, rk.qr_va, rk.kv_va, m_tokens)) {
                            try self.submitMat(rk, lay.wq_a, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.qr_va);
                            try self.submitMat(rk, lay.wkv, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.kv_va);
                        }
                        if (lay.is_index_source) {
                            try self.submitMat(rk, lay.indexer.?.weights_proj, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.w_idx_va + @as(u64, dropped) * idx_heads * 2);
                        }
                    }

                    const need_qr_i8 = (rk.w.quant_mode == .hi2_v6) and ((lay.wq_b == .hi2v6) or (lay.is_index_source and lay.indexer.?.wq_b == .hi2v6));
                    const all_qr_hi2 = (lay.wq_b == .hi2v6) and (!lay.is_index_source or lay.indexer.?.wq_b == .hi2v6);
                    const trellis_qn_k: ?hal.KernelDesc = if (!self.is_metal and rk.w.quant_mode == .trellismx) rk.k.trellis_rmsnorm_quant_i8_row else null;
                    const all_qr_i8 = (lay.wq_b == .i8_blk) and (!lay.is_index_source or lay.indexer.?.wq_b == .i8_blk);
                    const qn_fused_k: ?hal.KernelDesc = if (mtl) |m_k| m_k.ds41_rmsnorm_fwht_i8 else if (trellis_qn_k != null) trellis_qn_k else rk.k.ds41_rmsnorm_fwht_i8;
                    const qn_fused_ok = if (trellis_qn_k != null) ((q_rank & 3) == 0 and q_rank <= 5120) else (need_qr_i8 and rk.w.mc.hi2_rot_in <= 128 and (q_rank & 127) == 0 and q_rank <= 5120);
                    if (qn_fused_k != null and qn_fused_ok) {
                        try self.sub(rk, qn_fused_k.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormFwhtArgs{
                            .x_va = rk.qr_va,
                            .w_va = lay.q_norm_va,
                            .out_f16_va = if (trellis_qn_k != null) (if (all_qr_i8) 0 else rk.qr_va) else (if (all_qr_hi2) 0 else rk.qr_va),
                            .out_i8_va = rk.x_i8_alt_va,
                            .out_sc_va = rk.x_sc_alt_va,
                            .prev_gates_va = 0,
                            .m_tokens = m_tokens,
                            .hidden = q_rank,
                            .in_stride = q_rank,
                            .w_is_bf16 = @intFromBool(lay.q_norm_is_bf16),
                            .in_is_f32 = 0,
                            .rot_in = if (trellis_qn_k != null) 0 else rk.w.mc.hi2_rot_in,
                            .col_off = 0,
                            .seed = if (trellis_qn_k != null) 0 else rk.w.mc.hi2_col_seed,
                            .eps = eps,
                            .has_prev = 0,
                        });
                    } else {
                        try self.sub(rk, rk.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                            .x_va = rk.qr_va,
                            .w_va = lay.q_norm_va,
                            .out_va = rk.qr_va,
                            .m_tokens = m_tokens,
                            .hidden = q_rank,
                            .in_stride = q_rank,
                            .out_stride = q_rank,
                            .w_is_bf16 = @intFromBool(lay.q_norm_is_bf16),
                            .in_is_f32 = 0,
                            .out_is_f32 = 0,
                            .eps = eps,
                        });
                        try self.quantizeAct(rk, rk.qr_va, m_tokens, q_rank, rk.x_i8_alt_va, rk.x_sc_alt_va);
                    }
                    try self.submitMat(rk, lay.wq_b, rk.qr_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.q_va);
                    try self.sub(rk, rk.k.rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                        .x_va = rk.kv_va,
                        .w_va = lay.kv_norm_va,
                        .out_va = rk.kv_va,
                        .m_tokens = m_tokens,
                        .hidden = head_dim,
                        .in_stride = head_dim,
                        .out_stride = head_dim,
                        .w_is_bf16 = @intFromBool(lay.kv_norm_is_bf16),
                        .in_is_f32 = 0,
                        .out_is_f32 = 0,
                        .eps = eps,
                    });

                    // 3. Publish compressed main_kv & index_k if kv_source (projection batched; KV publish per slot)
                    if (do_prof and all_ranks_prefill and self.fitq2_pf_detail) {
                        try profTick.local(self, ri, 1, &local_marks, &ts_len);
                    } else if (do_prof and ri == 0) try profTick.tick(self, &p_acc, 1, &t_ph, use_gpu_ts, all_ranks, &ts_len);
                    if (lay.is_kv_source) {
                        rk.mat_kv_valid = false;
                        const owner = lay.kv_source_slot.?;
                        const comp = lay.compressor.?;
                        if (!fitq2_comp_batched) {
                            try self.submitMat(rk, comp.wkv, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.comp_kv_tmp_va);
                        }
                        if (ratio > 1) {
                            if (!fitq2_comp_batched) {
                                try self.submitMat(rk, comp.wgate.?, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.comp_gate_tmp_va);
                            }
                            if (save_verify_comp and batch_slots_opt == null) {
                                const cp_elems = m_tokens * head_dim;
                                const saved = kv.verifyCompRow(ri, owner, 0);
                                try self.sub(rk, rk.k.copy_rows, .{ (cp_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                                    .src_va = rk.comp_kv_tmp_va,
                                    .dst_va = saved.kv,
                                    .n_elems = cp_elems,
                                    .pad0 = 0,
                                });
                                try self.sub(rk, rk.k.copy_rows, .{ (cp_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                                    .src_va = rk.comp_gate_tmp_va,
                                    .dst_va = saved.gate,
                                    .n_elems = cp_elems,
                                    .pad0 = 0,
                                });
                            }
                        }
                    }

                    // Q and KV have separate arena allocations and validated,
                    // nonoverlapping row spans. The first packet orders all
                    // producers. The next normal consumer waits for the group.
                    const overlap_rope = self.fitq2_rope_batch and self.fitq2_joint_mla and
                        batch_slots_opt != null and batch_slots_opt.?.len <= 24 and !can_record_patch and
                        rk.w.quant_mode == .fitq2 and !lay.is_kv_source and
                        self.device.gfxTarget(rk.dev_idx) == hal.parseGfxTarget("gfx1030");
                    const n_kv_slots: usize = if (batch_slots_opt) |bs| bs.len else 1;
                    for (0..n_kv_slots) |si| {
                        const slot_m: u32 = if (batch_slots_opt) |bs| bs[si].verify_rows else m_tokens;
                        if (slot_m == 0) continue;
                        const slot_tok_off: u32 = if (batch_slots_opt != null) @intCast(si) else 0;
                        const slot_pos: u32 = if (batch_slots_opt) |bs| bs[si].start_pos else start_pos;
                        const slot_kv: *KvState = if (batch_slots_opt) |bs| bs[si].kv else kv;
                        const slot_rkv = &slot_kv.ranks[ri];
                        const slot_q_va = rk.q_va + @as(u64, slot_tok_off) * n_heads_loc * head_dim * 2;
                        const slot_kv_va = rk.kv_va + @as(u64, slot_tok_off) * head_dim * 2;

                        try self.issueMla(rk, rk.k.rope_partial, .{ n_heads_loc, slot_m, 1 }, 32, abi.Hix2Ds41RopeArgs{
                            .x_va = slot_q_va,
                            .m_tokens = slot_m,
                            .n_heads = n_heads_loc,
                            .head_dim = head_dim,
                            .rope_dim = mc.qk_rope_head_dim,
                            .start_pos = slot_pos,
                            .pos_stride = 1,
                            .inverse = 0,
                            .compressed = compressed,
                            .orig_max_pos = orig_pos,
                            .theta = rope_theta,
                            .factor = mc.rope_compress_factor,
                            .beta_fast = mc.rope_compress_beta_fast,
                            .beta_slow = mc.rope_compress_beta_slow,
                            .pad0 = 0,
                        }, !overlap_rope or si == 0);
                        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

                        try self.issueMla(rk, rk.k.rope_partial, .{ 1, slot_m, 1 }, 32, abi.Hix2Ds41RopeArgs{
                            .x_va = slot_kv_va,
                            .m_tokens = slot_m,
                            .n_heads = 1,
                            .head_dim = head_dim,
                            .rope_dim = mc.qk_rope_head_dim,
                            .start_pos = slot_pos,
                            .pos_stride = 1,
                            .inverse = 0,
                            .compressed = compressed,
                            .orig_max_pos = orig_pos,
                            .theta = rope_theta,
                            .factor = mc.rope_compress_factor,
                            .beta_fast = mc.rope_compress_beta_fast,
                            .beta_slow = mc.rope_compress_beta_slow,
                            .pad0 = 0,
                        }, !overlap_rope);
                        if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

                        if (lay.is_kv_source) {
                            const slot_ckv_va = rk.comp_kv_tmp_va + @as(u64, slot_tok_off) * head_dim * 2;
                            const slot_cg_va = rk.comp_gate_tmp_va + @as(u64, slot_tok_off) * head_dim * 2;
                            // Every rank restores its own partial state on rejection.
                            if (save_verify_comp and batch_slots_opt != null and ratio > 1) {
                                const offset = @as(u64, lay.kv_source_slot.?) * slot_kv.max_verify_tokens * head_dim * 2;
                                const length = slot_m * head_dim;
                                for ([_]u64{ slot_ckv_va, slot_cg_va }, [_]u64{ slot_rkv.verify_comp_kv_va, slot_rkv.verify_comp_gate_va }) |source, dst| {
                                    try self.sub(rk, rk.k.copy_rows, .{ (length + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41CopyRowsArgs{
                                        .src_va = source,
                                        .dst_va = dst + offset,
                                        .n_elems = length,
                                        .pad0 = 0,
                                    });
                                }
                            }
                            try self.submitKvPublishSlot(rk, slot_rkv, lay, slot_m, slot_pos, slot_ckv_va, slot_cg_va, patches_out, active_graph);
                        }
                    }

                    // 4. Indexer scoring & topk (run below Loop 1 so TP=W query-token sharding can gather cleanly).
                }

                if (end_at_keys and li == 20) {
                    // submitKvPublishSlot has committed compressed KV, index keys
                    // and any partial compressor pair. Persist the final SWA rows
                    // exactly as submitSparseMlaSlot does on the normal FP16 path.
                    for (self.ranks, 0..) |*rk, ri| {
                        const window_va = kv.ranks[ri].window_va + li * kv.window_cap * head_dim * 2;
                        const store = lastWindow(kv.window_cap, head_dim, start_pos, m_tokens, rk.kv_va, window_va);
                        try self.sub(rk, rk.k.kv_window_store, .{ store.m_tokens, (head_dim + 255) / 256, 1 }, .{ 256, 1, 1 }, store);
                    }
                    std.debug.print("[fitq2-prefix-keys] pos={d} rows={d} owner=20 paired={}\n", .{ start_pos, m_tokens, tail_step != null });
                    break;
                }

                // 4. Indexer scoring & topk: shard query tokens across TP=W ranks on long prefill chunks.
                const lay0_idx = &self.ranks[0].w.layers[li];
                const ratio0_idx = lay0_idx.compress_ratio;
                if (batch_slots_opt) |bs| {
                    if (lay0_idx.is_index_source and ratio0_idx > 0) {
                        var max_c_rows_batch: u32 = 0;
                        var max_batch_pos: u32 = 0;
                        for (bs) |bs_ref| {
                            max_c_rows_batch = @max(max_c_rows_batch, (bs_ref.start_pos + 1) / ratio0_idx);
                            max_batch_pos = @max(max_batch_pos, bs_ref.start_pos);
                        }
                        const cand_mask_stride_batch: u32 = @intCast(@min(
                            maxCompressedLen(mc, self.rcfg.max_seq_len),
                            maxCompressedLen(mc, max_batch_pos + 1),
                        ));
                        if (max_c_rows_batch > 0) {
                            const is_source = mc.candidate_source_layer_id >= 0 and li == @as(usize, @intCast(mc.candidate_source_layer_id));
                            const shard_query = jointIndexEligible(self.fitq2_joint_shardq, self.ranks.len, m_tokens, max_c_rows_batch, is_source) and
                                !self.is_metal and self.tp_group != null and parity_graph == null and idx_heads == 32 and idx_dim == 128 and idx_topk == 512 and
                                self.ranks[0].idx_sel_shard_va != 0;
                            // Diagnostic requests only. Recompute the same Q projection before
                            // each run because RoPE modifies it in place. Compare all selected
                            // indices after the TP gather and keep the grouped result.
                            const check = self.fitq2_check_index and max_c_rows_batch > idx_topk and idx_topk == 512;
                            const bytes = @as(usize, m_tokens) * idx_topk * 4;
                            const scratch = if (check) try self.allocator.alloc(u8, 5 * bytes) else null;
                            defer if (scratch) |mem| self.allocator.free(mem);
                            const grouped = self.fitq2_group_index;
                            defer self.fitq2_group_index = grouped;
                            for (0..@as(usize, if (check) 2 else 1)) |pass| {
                                self.fitq2_group_index = grouped and (!check or pass == 1);
                                for (self.ranks, 0..) |*rk, ri| {
                                    const lay = &rk.w.layers[li];
                                    const ratio = lay.compress_ratio;
                                    const idxr = lay.indexer.?;
                                    const owner = lay.index_source_slot.?;
                                    const kv_owner = lay.kv_source_slot.?;

                                    try self.submitMat(rk, idxr.wq_b, rk.qr_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.q_idx_va);

                                    // Keep Wq arithmetic and masking at the original
                                    // global offsets. Only the selected row IDs move.
                                    const part = computeIdxTokenShard(m_tokens, self.ranks.len, ri);
                                    const end: usize = if (shard_query) part.m_start + part.m_loc else bs.len;
                                    var si: usize = if (shard_query) part.m_start else 0;
                                    var span: u32 = 1;
                                    while (si < end) : (si += span) {
                                        span = 1;
                                        const bs_ref = bs[si];
                                        const slot_pos = bs_ref.start_pos;
                                        const max_c_rows_b: u32 = (slot_pos + 1) / ratio;
                                        if (max_c_rows_b == 0) continue;
                                        const rkv = &bs_ref.kv.ranks[ri];
                                        const use_i8_idx_now = !self.is_metal and rk.use_i8_idx and idx_dim == 128 and idx_heads <= 32 and rkv.index_k_i8_vas[kv_owner] != 0 and rk.q_idx_i8_va != 0;
                                        if (self.fitq2_group_index and use_i8_idx_now and parity_graph == null and
                                            rk.k.indexer_topk_radix != null and max_c_rows_batch <= cand_mask_stride_batch and
                                            max_c_rows_b > 0 and idx_heads == 32 and idx_dim == 128 and idx_topk == 512)
                                        {
                                            span = jointIndexSpan(bs, si, end, cand_mask_stride_batch, rk.scores_cap_floats);
                                            const tag: usize = @intFromBool(is_source);
                                            if (span > 1 and !self.fitq2_group_logged[tag]) {
                                                self.fitq2_group_logged[tag] = true;
                                                std.debug.print("[fitq2-group-index] source={} rows={d} rank={d} span={d} pitch={d}\n", .{ is_source, m_tokens, ri, span, cand_mask_stride_batch });
                                            }
                                        }
                                        const slot_q_idx_va = rk.q_idx_va + @as(u64, si) * idx_heads * idx_dim * 2;
                                        const slot_sel_va = if (shard_query)
                                            rk.idx_sel_shard_va + @as(u64, si - part.m_start) * idx_topk * 4
                                        else
                                            rk.selected_slots[owner] + @as(u64, si) * idx_topk * 4;

                                        try self.sub(rk, rk.k.rope_partial, .{ idx_heads, span, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                                            .x_va = slot_q_idx_va,
                                            .m_tokens = span,
                                            .n_heads = idx_heads,
                                            .head_dim = idx_dim,
                                            .rope_dim = mc.qk_rope_head_dim,
                                            .start_pos = slot_pos,
                                            .pos_stride = 1,
                                            .inverse = 0,
                                            .compressed = 1,
                                            .orig_max_pos = mc.rope_compress_orig_max_pos,
                                            .theta = mc.compress_rope_theta,
                                            .factor = mc.rope_compress_factor,
                                            .beta_fast = mc.rope_compress_beta_fast,
                                            .beta_slow = mc.rope_compress_beta_slow,
                                            .pad0 = 0,
                                        });
                                        if (use_i8_idx_now) {
                                            try self.sub(rk, rk.k.indexer_quant_i8.?, .{ (span * idx_heads + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerQuantI8Args{
                                                .src_f16_va = slot_q_idx_va,
                                                .dst_i8_va = rk.q_idx_i8_va,
                                                .dst_sc_va = rk.q_idx_sc_va,
                                                .n_rows = span * idx_heads,
                                                .head_dim = idx_dim,
                                                .src_stride = idx_dim,
                                                .pad0 = 0,
                                            });
                                        }
                                        try self.submitIndexerScoreAndTopk(
                                            rk,
                                            rkv,
                                            lay,
                                            li,
                                            span,
                                            slot_pos,
                                            @intCast(si),
                                            slot_q_idx_va,
                                            slot_sel_va,
                                            cand_mask_stride_batch,
                                            false,
                                            use_i8_idx_now,
                                            false,
                                            null,
                                            &null_graph,
                                            false,
                                        );
                                    }
                                }
                                if (shard_query) {
                                    var srcs: [4]u64 = undefined;
                                    var dsts: [4]u64 = undefined;
                                    for (self.ranks, 0..) |*rk, ri| {
                                        srcs[ri] = rk.idx_sel_shard_va;
                                        dsts[ri] = rk.selected_slots[lay0_idx.index_source_slot.?];
                                    }
                                    const chunk = computeIdxTokenShard(m_tokens, 4, 0).m_chunk;
                                    try self.tp_group.?.allGatherU32Async(&srcs, &dsts, @as(usize, chunk) * idx_topk, self.tp_queues[0..4]);
                                    if (m_tokens > self.fitq2_shardq_widest) {
                                        self.fitq2_shardq_widest = m_tokens;
                                        std.debug.print("[fitq2-shardq] rows={d} chunk={d} layer={d} compressed={d}\n", .{ m_tokens, chunk, li, max_c_rows_batch });
                                    }
                                }

                                if (scratch) |mem| {
                                    try self.syncAll();
                                    for (self.ranks, 0..) |*rk, ri| {
                                        const buf = rk.scratch_arena.buf;
                                        const va = rk.selected_slots[lay0_idx.index_source_slot.?];
                                        if (va < buf.va or va - buf.va + bytes > buf.size) return error.InvalidArgs;
                                        const ref = mem[ri * bytes ..][0..bytes];
                                        const test_row = mem[4 * bytes ..][0..bytes];
                                        try self.device.copyD2H(if (pass == 0) ref else test_row, buf, @intCast(va - buf.va));
                                        if (pass == 1 and !std.mem.eql(u8, ref, test_row)) {
                                            std.debug.print("[fitq2-index-mismatch] layer={d} rows={d} rank={d}\n", .{ li, m_tokens, ri });
                                            return error.InvalidArgs;
                                        }
                                    }
                                    if (pass == 1) std.debug.print("[fitq2-index-exact] layer={d} rows={d} ranks=4 ids={d}\n", .{ li, m_tokens, bytes });
                                }
                            }
                        }
                    }
                } else {
                    const max_c_rows0: u32 = if (lay0_idx.is_index_source and ratio0_idx > 0) (start_pos + m_tokens) / ratio0_idx else 0;
                    const is_cand_src0: bool = (lay0_idx.is_index_source and mc.candidate_source_layer_id >= 0 and li == @as(usize, @intCast(mc.candidate_source_layer_id)));
                    const use_cand0: bool = (lay0_idx.is_index_source and mc.candidate_source_layer_id >= 0 and li > @as(usize, @intCast(mc.candidate_source_layer_id)));
                    const prefill_shard = shouldShardCompIdx(
                        self.is_metal,
                        self.ranks.len,
                        self.tp_group != null,
                        parity_graph != null,
                        lay0_idx.is_index_source,
                        m_tokens,
                        max_c_rows0,
                        use_cand0 and cand_sharded_for_chunk,
                        self.ranks[0].idx_sel_shard_va != 0,
                    );
                    if (is_cand_src0) {
                        cand_sharded_for_chunk = prefill_shard;
                    }
                    if (lay0_idx.is_index_source and max_c_rows0 > 0) {
                        const bypass_idx = KvState.ds41ShouldBypassIndexer(
                            self.is_metal,
                            self.fitq2_check_index,
                            parity_graph != null,
                            self.ranks[0].k.indexer_topk_radix != null,
                            use_cand0,
                            is_cand_src0,
                            prefill_shard,
                            max_c_rows0,
                            idx_topk,
                            mc.candidate_block_size,
                            mc.candidate_topk_blocks,
                        );
                        const solo = !bypass_idx and soloIndexEligible(self.fitq2_solo_index, self.ranks.len, m_tokens, max_c_rows0, start_pos + m_tokens, is_cand_src0) and
                            self.tp_group != null and !self.is_metal and parity_graph == null and dropped == 0 and
                            total_rows == m_tokens and idx_heads == 32 and idx_dim == 128 and idx_topk == 512 and
                            self.ranks[0].idx_sel_shard_va != 0;
                        const narrow = !bypass_idx and self.fitq2_narrow_index and !solo and !prefill_shard and !use_cand0 and
                            !self.is_metal and parity_graph == null and !self.fitq2_group_index and
                            dropped == 0 and total_rows == m_tokens and allowSoloVerifyRows(m_tokens, self.d7_prompt != 0, self.fitq2_solo9, true) and
                            idx_heads == 32 and idx_dim == 128 and idx_topk == 512 and
                            self.ranks[0].k.indexer_score_i8_narrow != null and self.ranks[0].use_i8_idx and
                            self.ranks[0].scores_cap_floats >= @as(usize, m_tokens) * max_c_rows0;
                        const check = (solo or narrow) and self.fitq2_check_index;
                        const score_bytes = @as(usize, m_tokens) * max_c_rows0 * 4;
                        const scores = if (check and narrow) try self.allocator.alloc(u8, 5 * score_bytes) else null;
                        defer if (scores) |mem| self.allocator.free(mem);
                        const bytes = @as(usize, m_tokens) * idx_topk * 4;
                        const scratch = if (check) try self.allocator.alloc(u8, 5 * bytes) else null;
                        defer if (scratch) |mem| self.allocator.free(mem);
                        for (0..@as(usize, if (check) 2 else 1)) |pass| {
                            const shard_idx_now = prefill_shard or (solo and (!check or pass == 1));
                            for (self.ranks, 0..) |*rk, ri| {
                                const patches_out: ?*std.ArrayList(DecodePatch) = if (parity_graph) |pg| &pg.ranks[ri].patches else null;
                                const active_graph: *const ?aql_graph.AqlGraph = if (parity_graph) |pg| &pg.ranks[ri].segs[if (ri == 0) cur_seg else 0] else &null_graph;
                                const can_record_patch = (patches_out != null);
                                const lay = &rk.w.layers[li];
                                const rkv = &kv.ranks[ri];
                                const ratio = lay.compress_ratio;
                                const idxr = lay.indexer.?;
                                const owner = lay.index_source_slot.?;
                                const kv_owner = lay.kv_source_slot.?;
                                const max_c_rows: u32 = (start_pos + m_tokens) / ratio;
                                const original = if (shard_idx_now)
                                    computeIdxTokenShard(total_rows, self.ranks.len, ri)
                                else
                                    IdxTokenShard{ .m_chunk = total_rows, .m_start = 0, .m_loc = total_rows };
                                const part = TaperShard.cut(original, dropped);
                                const shard = IdxTokenShard{ .m_chunk = original.m_chunk, .m_start = part.local_start, .m_loc = part.count };
                                if (shard.m_loc == 0) continue;
                                const slice_start_pos: u32 = start_pos + shard.m_start;
                                const slice_qr_va = rk.qr_va + @as(u64, shard.m_start) * q_rank * 2;
                                const slice_x_i8_alt_va = rk.x_i8_alt_va + @as(u64, shard.m_start) * q_rank;
                                const slice_x_sc_alt_va = rk.x_sc_alt_va + @as(u64, shard.m_start) * 4;
                                const out_sel_base = (if (shard_idx_now) rk.idx_sel_shard_va else rk.selected_slots[owner]) + @as(u64, part.skip) * idx_topk * 4;

                                // Keep the original projection width and reduction order at decode.
                                // Only rotate and score the local contiguous rows. Quantization
                                // writes them to local row zero, while masks keep global offsets.
                                const query = rk.q_idx_va + (if (solo) @as(u64, shard.m_start) * idx_heads * idx_dim * 2 else 0);
                                const use_i8_idx_now = !self.is_metal and rk.use_i8_idx and idx_dim == 128 and idx_heads <= 32 and rkv.index_k_i8_vas[kv_owner] != 0 and rk.q_idx_i8_va != 0;
                                if (!bypass_idx) {
                                    if (solo) {
                                        try self.submitMat(rk, idxr.wq_b, rk.qr_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.q_idx_va);
                                    } else {
                                        try self.submitMat(rk, idxr.wq_b, slice_qr_va, slice_x_i8_alt_va, slice_x_sc_alt_va, shard.m_loc, rk.q_idx_va);
                                    }
                                    try self.sub(rk, rk.k.rope_partial, .{ idx_heads, shard.m_loc, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41RopeArgs{
                                        .x_va = query,
                                        .m_tokens = shard.m_loc,
                                        .n_heads = idx_heads,
                                        .head_dim = idx_dim,
                                        .rope_dim = mc.qk_rope_head_dim,
                                        .start_pos = slice_start_pos,
                                        .pos_stride = 1,
                                        .inverse = 0,
                                        .compressed = 1,
                                        .orig_max_pos = mc.rope_compress_orig_max_pos,
                                        .theta = mc.compress_rope_theta,
                                        .factor = mc.rope_compress_factor,
                                        .beta_fast = mc.rope_compress_beta_fast,
                                        .beta_slow = mc.rope_compress_beta_slow,
                                        .pad0 = 0,
                                    });
                                    if (can_record_patch) try recordPatch(patches_out, active_graph, .{ .ka_off = 0, .kind = .rope_pos });

                                    if (use_i8_idx_now) {
                                        try self.sub(rk, rk.k.indexer_quant_i8.?, .{ (shard.m_loc * idx_heads + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerQuantI8Args{
                                            .src_f16_va = query,
                                            .dst_i8_va = rk.q_idx_i8_va,
                                            .dst_sc_va = rk.q_idx_sc_va,
                                            .n_rows = shard.m_loc * idx_heads,
                                            .head_dim = idx_dim,
                                            .src_stride = idx_dim,
                                            .pad0 = 0,
                                        });
                                    }
                                }
                                if (narrow and !use_i8_idx_now) return error.InvalidArgs;
                                try self.submitIndexerScoreAndTopk(
                                    rk,
                                    rkv,
                                    lay,
                                    li,
                                    shard.m_loc,
                                    slice_start_pos,
                                    shard.m_start + dropped,
                                    query,
                                    out_sel_base,
                                    max_c_rows,
                                    narrow and (!check or pass == 1),
                                    use_i8_idx_now,
                                    can_record_patch,
                                    patches_out,
                                    active_graph,
                                    bypass_idx,
                                );
                            }
                            if (shard_idx_now) {
                                const w = self.ranks.len;
                                const owner = lay0_idx.index_source_slot.?;
                                const m_chunk = computeIdxTokenShard(total_rows, w, 0).m_chunk;
                                var in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
                                var out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
                                for (0..w) |ri| {
                                    in_vas[ri] = self.ranks[ri].idx_sel_shard_va;
                                    out_vas[ri] = self.ranks[ri].selected_slots[owner];
                                }
                                try self.tp_group.?.allGatherU32Async(
                                    in_vas[0..w],
                                    out_vas[0..w],
                                    @as(usize, m_chunk) * idx_topk,
                                    self.tp_queues[0..w],
                                );
                            }
                            if (scratch) |mem| {
                                try self.syncAll();
                                for (self.ranks, 0..) |*rk, ri| {
                                    const buf = rk.scratch_arena.buf;
                                    const va = rk.selected_slots[lay0_idx.index_source_slot.?];
                                    if (va < buf.va or va - buf.va + bytes > buf.size) return error.InvalidArgs;
                                    const ref = mem[ri * bytes ..][0..bytes];
                                    const out = mem[4 * bytes ..][0..bytes];
                                    try self.device.copyD2H(if (pass == 0) ref else out, buf, @intCast(va - buf.va));
                                    if (pass == 1 and !std.mem.eql(u8, ref, out)) return error.IndexSelectionMismatch;
                                    if (scores) |score_buf| {
                                        const addr = rk.scores_va;
                                        if (addr < buf.va or addr - buf.va + score_bytes > buf.size) return error.InvalidArgs;
                                        const gold = score_buf[ri * score_bytes ..][0..score_bytes];
                                        const got = score_buf[4 * score_bytes ..][0..score_bytes];
                                        try self.device.copyD2H(if (pass == 0) gold else got, buf, @intCast(addr - buf.va));
                                        if (pass == 1 and !std.mem.eql(u8, gold, got)) return error.IndexScoreMismatch;
                                    }
                                }
                                if (pass == 1 and narrow) std.debug.print("[fitq2-narrow-exact] layer={d} rows={d} ranks=4 score_bytes={d} ids_bytes={d}\n", .{ li, m_tokens, score_bytes, bytes });
                                if (pass == 1 and solo) std.debug.print("[fitq2-solo-index-exact] layer={d} rows={d} ranks=4 bytes={d} compressed={d}\n", .{ li, m_tokens, bytes, max_c_rows0 });
                            }
                            if (solo and shard_idx_now and m_tokens > self.fitq2_shardq_widest) {
                                self.fitq2_shardq_widest = m_tokens;
                                std.debug.print("[fitq2-solo-index] rows={d} layer={d} compressed={d}\n", .{ m_tokens, li, max_c_rows0 });
                            }
                        }
                    }
                }

                if (do_prof) try profTick.tick(self, &p_acc, 2, &t_ph, use_gpu_ts, all_ranks, &ts_len);

                for (self.ranks, 0..) |*rk, ri| {
                    const patches_out: ?*std.ArrayList(DecodePatch) = if (parity_graph) |pg| &pg.ranks[ri].patches else null;
                    const active_graph: *const ?aql_graph.AqlGraph = if (parity_graph) |pg| &pg.ranks[ri].segs[if (ri == 0) cur_seg else 0] else &null_graph;
                    const lay = &rk.w.layers[li];
                    const plan = rk.w.tp_plan;
                    const n_heads_loc = plan.n_heads_local;
                    const o_groups_loc = plan.o_groups_local;
                    const mtl = rk.k.metal;

                    if (ri == 0 and (self.d7_prompt != 0 or batch_slots_opt != null) and self.d7_native != null) {
                        if (li >= 37) try self.d7RowsBatch(batch_slots_opt, "kv", li, start_pos, m_tokens, head_dim * 2, rk.scratch_arena.buf, rk.kv_va);
                        if (li == 32 or li == 36) try self.d7RowsBatch(batch_slots_opt, "picks", li, start_pos, m_tokens, idx_topk * 4, rk.scratch_arena.buf, rk.selected_slots[lay.index_source_slot.?]);
                    }
                    // 5. Sparse MLA + SWA window store + inverse RoPE + grouped wo_a -> wo_b
                    if (batch_slots_opt) |bs| {
                        if (parity_graph != null or !try self.tryJointMla(rk, ri, li, bs)) {
                            for (bs, 0..) |bs_ref, si| {
                                if (bs_ref.verify_rows == 0) continue;
                                const tok_b: u64 = @intCast(si);
                                const slot_q_va = rk.q_va + tok_b * n_heads_loc * head_dim * 2;
                                const slot_kv_va = rk.kv_va + tok_b * head_dim * 2;
                                const slot_o_va = rk.o_va + tok_b * n_heads_loc * head_dim * 2;
                                const slot_sel_off = tok_b * idx_topk * 4;
                                try self.submitSparseMlaSlot(
                                    rk,
                                    bs_ref.kv,
                                    ri,
                                    li,
                                    bs_ref.verify_rows,
                                    bs_ref.start_pos,
                                    slot_q_va,
                                    slot_kv_va,
                                    slot_o_va,
                                    slot_sel_off,
                                    null,
                                    null,
                                    &null_graph,
                                );
                            }
                        }
                    } else {
                        try self.submitSparseMlaSlot(
                            rk,
                            kv,
                            ri,
                            li,
                            m_tokens,
                            start_pos,
                            rk.q_va,
                            rk.kv_va,
                            rk.o_va,
                            @as(u64, dropped) * idx_topk * 4,
                            parity_graph,
                            patches_out,
                            active_graph,
                        );
                    }

                    // Grouped wo_a -> wo_b
                    if (do_prof and all_ranks_prefill and self.fitq2_pf_detail) {
                        try profTick.local(self, ri, 3, &local_marks, &ts_len);
                    } else if (do_prof and ri == 0) try profTick.tick(self, &p_acc, 3, &t_ph, use_gpu_ts, all_ranks, &ts_len);
                    const o_grp_in = (n_heads_loc * head_dim) / o_groups_loc;
                    var fused_wo_a_to_b = false;
                    var wo_a_all_hi2 = (mtl != null and lay.wo_a_descs_va != 0);
                    var wo_a_all_2p = wo_a_all_hi2 and
                        (m_tokens >= self.rcfg.prefill_nax_min_m) and
                        (o_groups_loc > 0) and
                        (o_grp_in & 31) == 0 and (o_rank & 15) == 0 and
                        rk.w.mc.hi2_blk_k == 0 and rk.w.mc.hi2_rot_in <= 128 and
                        mtl.?.fwht_quant_i8_grouped != null and mtl.?.v6_wo_a_pf_nax_64x64_2p != null;
                    var wo_a_all_p8 = wo_a_all_hi2;
                    var wo_a_all_coal = wo_a_all_hi2 and self.is_metal and self.m1_kernel_override != 1 and (mtl != null and mtl.?.v6_gemv_a8_dsv41_soa_coal != null);
                    if (wo_a_all_hi2) {
                        for (0..o_groups_loc) |g| {
                            switch (lay.wo_a_groups[g]) {
                                .hi2v6 => |hm| {
                                    if ((hm.desc.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0) {
                                        wo_a_all_hi2 = false;
                                        wo_a_all_2p = false;
                                        wo_a_all_p8 = false;
                                        wo_a_all_coal = false;
                                    } else {
                                        if ((hm.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0 or hm.desc.blk_k != 0 or hm.desc.k_cols != o_grp_in or hm.desc.r_total != o_rank) {
                                            wo_a_all_2p = false;
                                            wo_a_all_p8 = false;
                                        } else if (hm.desc.uniform_cid != 23) {
                                            wo_a_all_p8 = false;
                                        }
                                        if (!self.isSoaCoalDesc(hm.desc)) wo_a_all_coal = false;
                                    }
                                },
                                else => {
                                    wo_a_all_hi2 = false;
                                    wo_a_all_2p = false;
                                    wo_a_all_p8 = false;
                                    wo_a_all_coal = false;
                                },
                            }
                        }
                    }
                    if (wo_a_all_2p) {
                        try self.sub(rk, mtl.?.fwht_quant_i8_grouped.?, .{ m_tokens * o_groups_loc, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FwhtQuantI8Args{
                            .x_va = rk.o_va,
                            .inv_col_scale_va = 0,
                            .experts_desc_va = 0,
                            .router_ids_va = 0,
                            .out_i8_va = rk.x_i8_va,
                            .out_sc_va = rk.x_sc_va,
                            .n_rows = m_tokens * o_groups_loc,
                            .x_src_div = 1,
                            .expert_mod = o_groups_loc,
                            .k_cols = o_grp_in,
                            .rot_in = rk.w.mc.hi2_rot_in,
                            .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
                            .gate_cap = 0.0,
                            .up_cap = 0.0,
                            .col_off = 0,
                            .seed = rk.w.mc.hi2_col_seed,
                        });
                        const n_kt_wo = o_grp_in / 16;
                        try self.sub(rk, mtl.?.v6_decode_batch_i8_soa_u4, .{ o_rank / 16, (n_kt_wo + 15) / 16, o_groups_loc }, .{ 128, 1, 1 }, abi.Hix2V6DecodeBatchI8Args{
                            .desc_va = lay.wo_a_descs_va,
                            .active_eids_va = 0,
                            .out_i8_va = rk.w_i8_pf_va,
                            .r_total = o_rank,
                            .n_kt = n_kt_wo,
                            .expert_mod = o_groups_loc,
                            .u_off = 0,
                            .u_cnt = o_groups_loc,
                            ._pad0 = 0,
                        });
                        try self.sub(rk, mtl.?.v6_wo_a_pf_nax_64x64_2p.?, .{ (o_rank + 63) / 64, (m_tokens + 63) / 64, o_groups_loc }, .{ 128, 1, 1 }, abi.Hix2V6MoeTwoPassArgs{
                            .x_g_i8_va = rk.x_i8_va,
                            .x_g_sc_va = rk.x_sc_va,
                            .w_batch_i8_va = rk.w_i8_pf_va,
                            .desc_va = lay.wo_a_descs_va,
                            .active_eids_va = 0,
                            .active_offs_va = 0,
                            .sorted_pairs_va = 0,
                            .out_va = rk.grouped_va,
                            .out_stride = o_groups_loc * o_rank,
                            .expert_mod = o_groups_loc,
                            .u_off = m_tokens,
                            .u_cnt = o_groups_loc,
                            .out_f32 = 0,
                            ._pad0 = 0,
                        });
                    } else if (wo_a_all_hi2) {
                        try self.quantizeAct(rk, rk.o_va, m_tokens * o_groups_loc, o_grp_in, rk.x_i8_va, rk.x_sc_va);
                        const wo_args = abi.Hix2V5GemvA8Args{
                            .x_i8_va = rk.x_i8_va,
                            .x_sc_va = rk.x_sc_va,
                            .desc_va = lay.wo_a_descs_va,
                            .router_ids_va = 0,
                            .out_va = rk.grouped_va,
                            .m_tokens = if (m_tokens == 1) o_groups_loc else m_tokens,
                            .out_stride = o_rank,
                            .expert_mod = o_groups_loc,
                            .x_src_div = 1,
                            .out_f32 = 0,
                            .use_slc = 0,
                        };
                        if (m_tokens == 1) {
                            const m1_wo: M1KernelSel = if (wo_a_all_p8 and self.m1_kernel_override != 1)
                                (if (mtl.?.v6_gemv_a8_dsv41_p8_r4) |m|
                                    .{ .kd = m, .blk = .{ 128, 1, 1 }, .row_div = 4 }
                                else
                                    .{ .kd = mtl.?.v6_gemv_a8_dsv41_soa_u4, .blk = .{ 128, 1, 1 } })
                            else if (wo_a_all_coal)
                                .{ .kd = mtl.?.v6_gemv_a8_dsv41_soa_coal.?, .blk = .{ 256, 1, 1 } }
                            else
                                self.selectM1Kernel(rk, true);
                            try self.sub(rk, m1_wo.kd, .{ (o_rank + m1_wo.row_div - 1) / m1_wo.row_div, o_groups_loc, 1 }, m1_wo.blk, wo_args);
                        } else if (m_tokens <= 8) {
                            if (wo_a_all_p8 and self.m1_kernel_override != 1 and (o_grp_in & 63) == 0 and (o_rank & 15) == 0 and mtl.?.v6_p8_nax_16x64 != null) {
                                try self.sub(rk, mtl.?.v6_p8_nax_16x64.?, .{ (o_rank + 63) / 64, 1, @intCast(o_groups_loc) }, .{ 128, 1, 1 }, wo_args);
                            } else {
                                try self.sub(rk, mtl.?.v6_wo_a_dsv41_sk16_m8, .{ (o_rank + 15) / 16, o_groups_loc, 1 }, .{ 512, 1, 1 }, wo_args);
                            }
                        } else {
                            try self.sub(rk, mtl.?.v6_wo_a_tg_nax_64x64, .{ (o_rank + 63) / 64, (m_tokens + 63) / 64, o_groups_loc }, .{ 256, 1, 1 }, wo_args);
                        }
                    } else if (self.is_metal and lay.wo_a_mxfp != null and rk.mk_opt != null and (n_heads_loc * head_dim) == (o_groups_loc * o_grp_in) and
                        (if (m_tokens <= 8) rk.mk_opt.?.mxfp8_wo_a_gemv != null else rk.mk_opt.?.mxfp8_wo_a_gemm != null))
                    {
                        const wm = lay.wo_a_mxfp.?;
                        const woa_args = abi.Hix2Ds41Mxfp8WoAArgs{
                            .a_va = rk.o_va,
                            .b_q_va = wm.q_va,
                            .b_scale_va = wm.sc_va,
                            .c_va = rk.grouped_va,
                            .m_tokens = m_tokens,
                            .o_groups = o_groups_loc,
                            .group_n = wm.group_n,
                            .group_k = wm.group_k,
                            .q_stride = wm.q_stride,
                            .sc_stride = wm.sc_stride,
                            .scale_mode = wm.scale_mode,
                            .layout_flags = abi.HIX2_MXFP_LAYOUT_N_MAJOR,
                        };
                        if (m_tokens <= 8) {
                            try self.sub(rk, rk.mk_opt.?.mxfp8_wo_a_gemv.?, .{ (wm.group_n + 3) / 4, o_groups_loc, 1 }, .{ 128, 1, 1 }, woa_args);
                        } else {
                            try self.sub(rk, rk.mk_opt.?.mxfp8_wo_a_gemm.?, .{ (wm.group_n + 63) / 64, (m_tokens + 63) / 64, o_groups_loc }, .{ 128, 1, 1 }, woa_args);
                        }
                    } else if (!self.is_metal and m_tokens <= 6 and o_groups_loc > 1 and
                        @as(u32, m_tokens) * o_groups_loc <= 255 and
                        (n_heads_loc * head_dim) == (o_groups_loc * o_grp_in) and
                        (o_rank & 15) == 0 and lay.wo_a_descs_va != 0 and
                        rk.k.v6_wo_a_soa_m6 != null and
                        blk: {
                            for (0..o_groups_loc) |g| {
                                switch (lay.wo_a_groups[g]) {
                                    .hi2v6 => |hm| {
                                        if ((hm.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0 or
                                            (hm.desc.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0 or
                                            hm.desc.k_cols != o_grp_in or hm.desc.r_total != o_rank)
                                        {
                                            break :blk false;
                                        }
                                    },
                                    else => break :blk false,
                                }
                            }
                            break :blk true;
                        })
                    {
                        try self.quantizeAct(rk, rk.o_va, m_tokens * o_groups_loc, o_grp_in, rk.x_i8_va, rk.x_sc_va);
                        const wo_a_args = abi.Hix2V5GemvA8Args{
                            .x_i8_va = rk.x_i8_va,
                            .x_sc_va = rk.x_sc_va,
                            .desc_va = lay.wo_a_descs_va,
                            .router_ids_va = 0,
                            .out_va = rk.grouped_va,
                            .m_tokens = m_tokens,
                            .out_stride = o_rank,
                            .expert_mod = o_groups_loc,
                            .x_src_div = 1,
                            .out_f32 = 0,
                            .use_slc = arch_spec.v5GemvUseSlcFlags(false, false, util.env.isKirPrefetchEnabled()),
                        };
                        try self.sub(rk, rk.k.v6_wo_a_soa_m6.?, .{ o_rank / 16, o_groups_loc, 1 }, .{ 128, 1, 1 }, wo_a_args);
                    } else if (m_tokens == 1) {
                        for (0..o_groups_loc) |g| {
                            const grp_in_va = rk.o_va + @as(u64, g) * o_grp_in * 2;
                            try self.quantizeAct(rk, grp_in_va, 1, o_grp_in, rk.x_i8_va, rk.x_sc_va);
                            try self.submitMat(
                                rk,
                                lay.wo_a_groups[g],
                                grp_in_va,
                                rk.x_i8_va,
                                rk.x_sc_va,
                                1,
                                rk.grouped_va + @as(u64, g) * o_rank * 2,
                            );
                        }
                    } else if (o_groups_loc == 1) {
                        if (self.canFuseWoAToB(rk, lay.wo_a_groups[0..1], lay.wo_b, o_rank, m_tokens)) {
                            const st = &rk.dense_fitq2.?;
                            try self.submitFitq2DenseSkipUnrot(rk, lay.wo_a_groups[0].fitq2, &st.kernels, st.scratch, rk.o_va, o_grp_in, rk.grouped_va, o_rank, m_tokens);
                            fused_wo_a_to_b = true;
                        } else {
                            try self.quantizeAct(rk, rk.o_va, m_tokens, o_grp_in, rk.x_i8_va, rk.x_sc_va);
                            try self.submitMat(rk, lay.wo_a_groups[0], rk.o_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.grouped_va);
                        }
                    } else {
                        const row_in_stride = n_heads_loc * head_dim;
                        const row_out_stride = o_groups_loc * o_rank;
                        const in_elems = m_tokens * o_grp_in;
                        const out_elems = m_tokens * o_rank;
                        const can_strided_in = (!self.is_metal and rk.w.quant_mode == .hi2_v6 and rk.k.ds41_fwht_quant_i8_strided != null and (o_grp_in & 127) == 0 and rk.w.mc.hi2_rot_in <= 128);
                        var all_strided_hi2 = can_strided_in and o_groups_loc > 1;
                        if (all_strided_hi2) {
                            for (0..o_groups_loc) |g| {
                                if (lay.wo_a_groups[g] != .hi2v6) {
                                    all_strided_hi2 = false;
                                    break;
                                }
                            }
                        }
                        if (!all_strided_hi2) {
                            fused_wo_a_to_b = self.canFuseWoAToB(rk, lay.wo_a_groups[0..o_groups_loc], lay.wo_b, o_rank, m_tokens);
                        }
                        if (all_strided_hi2) {
                            // Batch all o_groups_loc FWHT-128+INT8 quantizations into a single launch (grid.y = o_groups_loc).
                            try self.sub(rk, rk.k.ds41_fwht_quant_i8_strided.?, .{ m_tokens, o_groups_loc, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41FwhtQuantStridedArgs{
                                .x_va = rk.o_va,
                                .out_i8_va = rk.x_i8_va,
                                .out_sc_va = rk.x_sc_va,
                                .n_rows = m_tokens,
                                .k_cols = o_grp_in,
                                .src_stride = row_in_stride,
                                .rot_in = rk.w.mc.hi2_rot_in,
                                .col_off = 0,
                                .seed = rk.w.mc.hi2_col_seed,
                            });
                            if (lay.wo_a_descs_va != 0 and rk.k.v6_pf_dot4_64x128x64_soa_fast != null and
                                canBatchWoASoaFast(lay.wo_a_groups[0..o_groups_loc], m_tokens, o_rank, o_grp_in, rk.live_cus))
                            {
                                // Single batched BM=64 GEMM across all o_groups_loc groups (blockIdx.z = group).
                                try self.sub(rk, rk.k.v6_pf_dot4_64x128x64_soa_fast.?, .{ (o_rank + 127) / 128, (m_tokens + 63) / 64, o_groups_loc }, .{ 256, 1, 1 }, abi.Hix2V6GemmA8DualArgs{
                                    .base = abi.Hix2V5GemmA8Args{
                                        .x_i8_va = rk.x_i8_va,
                                        .x_sc_va = rk.x_sc_va,
                                        .sorted_ids_va = 0,
                                        .cta_info_va = 0,
                                        .num_ctas_va = 0,
                                        .descs_va = lay.wo_a_descs_va,
                                        .out_va = rk.grouped_va,
                                        .pairs = m_tokens,
                                        .x_src_div = 1,
                                        .out_stride = row_out_stride,
                                        .expert_mod = 0,
                                        .out_f32 = arch_spec.v5GemmOutF32Flags(false, util.env.isKirPrefetchEnabled()),
                                        .split_k = 0,
                                    },
                                    .descs3_va = 0,
                                    .out3_va = 0,
                                });
                            } else {
                                for (0..o_groups_loc) |g| {
                                    const grp_out_va = rk.grouped_va + @as(u64, g) * o_rank * 2;
                                    const g_x_i8 = rk.x_i8_va + @as(u64, g) * m_tokens * o_grp_in;
                                    const g_x_sc = rk.x_sc_va + @as(u64, g) * m_tokens * 4;
                                    try self.submitMatStrided(rk, lay.wo_a_groups[g], rk.q_idx_va, g_x_i8, g_x_sc, m_tokens, grp_out_va, row_out_stride);
                                }
                            }
                        } else for (0..o_groups_loc) |g| {
                            const grp_in_va = rk.o_va + @as(u64, g) * o_grp_in * 2;
                            const grp_out_va = rk.grouped_va + @as(u64, g) * o_rank * 2;
                            const mat_g = lay.wo_a_groups[g];
                            const skip_in_copy = can_strided_in and (mat_g == .hi2v6);
                            const skip_in_copy_trellis = (!self.is_metal and rk.w.quant_mode == .trellismx and mat_g == .i8_blk and
                                rk.k.trellis_quant_i8_row != null and (o_grp_in & 3) == 0 and (row_in_stride & 3) == 0);
                            const skip_in_copy_fitq2 = (!self.is_metal and mat_g == .fitq2 and rk.dense_fitq2 != null);
                            const skip_out_copy = (!self.is_metal and mat_g != .f16_or_bf16);
                            if (skip_in_copy_fitq2) {
                                const st = &rk.dense_fitq2.?;
                                if (fused_wo_a_to_b) {
                                    try self.submitFitq2DenseSkipUnrot(rk, mat_g.fitq2, &st.kernels, st.scratch, grp_in_va, row_in_stride, grp_out_va, row_out_stride, m_tokens);
                                } else {
                                    try self.submitFitq2Dense(rk, mat_g.fitq2, &st.kernels, st.scratch, grp_in_va, row_in_stride, grp_out_va, row_out_stride, m_tokens);
                                }
                                continue;
                            } else if (skip_in_copy) {
                                try self.sub(rk, rk.k.ds41_fwht_quant_i8_strided.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41FwhtQuantStridedArgs{
                                    .x_va = grp_in_va,
                                    .out_i8_va = rk.x_i8_va,
                                    .out_sc_va = rk.x_sc_va,
                                    .n_rows = m_tokens,
                                    .k_cols = o_grp_in,
                                    .src_stride = row_in_stride,
                                    .rot_in = rk.w.mc.hi2_rot_in,
                                    .col_off = 0,
                                    .seed = rk.w.mc.hi2_col_seed,
                                });
                            } else if (skip_in_copy_trellis) {
                                try self.quantizeActStrided(rk, grp_in_va, m_tokens, o_grp_in, row_in_stride, rk.x_i8_va, rk.x_sc_va);
                            } else {
                                try self.sub(rk, rk.k.strided_copy_2d, .{ (in_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                                    .src_va = grp_in_va,
                                    .dst_va = rk.q_idx_va,
                                    .m_tokens = m_tokens,
                                    .width = o_grp_in,
                                    .src_stride = row_in_stride,
                                    .dst_stride = o_grp_in,
                                });
                                try self.quantizeAct(rk, rk.q_idx_va, m_tokens, o_grp_in, rk.x_i8_va, rk.x_sc_va);
                            }
                            if (skip_out_copy) {
                                try self.submitMatStrided(rk, mat_g, rk.q_idx_va, rk.x_i8_va, rk.x_sc_va, m_tokens, grp_out_va, row_out_stride);
                            } else {
                                try self.submitMat(rk, mat_g, rk.q_idx_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.norm_out_va);
                                try self.sub(rk, rk.k.strided_copy_2d, .{ (out_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41StridedCopy2dArgs{
                                    .src_va = rk.norm_out_va,
                                    .dst_va = grp_out_va,
                                    .m_tokens = m_tokens,
                                    .width = o_rank,
                                    .src_stride = o_rank,
                                    .dst_stride = row_out_stride,
                                });
                            }
                        }
                    }
                    const o_tot = o_groups_loc * o_rank;
                    if (fused_wo_a_to_b) {
                        const st = &rk.dense_fitq2.?;
                        const wo_b = lay.wo_b.fitq2;
                        try self.submitUnrotQuantWoAToB(rk, lay.wo_a_groups[0..o_groups_loc], wo_b, o_rank, m_tokens);
                        if (util.env.fitq2_preset.active == .off) {
                            try self.submitFitq2DenseOpts(rk, wo_b, &st.kernels, st.scratch, rk.grouped_va, o_tot, rk.delta_va, wo_b.desc.r_total, m_tokens, .{ .skip_quant = true });
                        } else {
                            try self.submitFitq2Phase(rk, wo_b, &st.kernels, st.scratch, rk.grouped_va, o_tot, rk.delta_va, wo_b.desc.r_total, m_tokens, true, .full, true);
                        }
                    } else {
                        try self.quantizeActWithOff(rk, rk.grouped_va, m_tokens, o_tot, lay.wo_b.colOff(), rk.x_i8_va, rk.x_sc_va);
                        try self.submitMat(rk, lay.wo_b, rk.grouped_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.delta_va);
                    }
                }

                if (do_prof) try profTick.tick(self, &p_acc, 4, &t_ph, use_gpu_ts, all_ranks, &ts_len);
                const steer_attn_active = steer_ctx.wantsAttnHook(&self.steer, &self.act_prog, li);
                var attn_ar_mhc_fused = false;
                if (self.ranks.len > 1) {
                    if (!steer_attn_active) {
                        attn_ar_mhc_fused = try self.tryAllReduceMhcCombineF16(cur_gates_vas[0..self.ranks.len], m_tokens, h, res_f32);
                    }
                    if (!attn_ar_mhc_fused) {
                        try self.allReduceF16(getDeltaVa, @as(usize, m_tokens) * h);
                    }
                }
                if (steer_attn_active) {
                    try self.submitSteerSite(parity_graph, cur_seg, steer_ctx, .attn_sub_out, li, m_tokens);
                }
                if (do_prof) try profTick.tick(self, &p_acc, 5, &t_ph, use_gpu_ts, all_ranks, &ts_len);

                const shard_mhc_ffn = shouldShardMhcGates(
                    self.is_metal,
                    self.ranks.len,
                    self.tp_group != null,
                    parity_graph != null,
                    m_tokens,
                    self.ranks[0].mhc_gates_shard_va != 0,
                );
                var did_ffn_combine_collapse = false;
                if (shard_mhc_ffn) {
                    const want_ffn_fuse = !attn_ar_mhc_fused and self.ranks[0].w.quant_mode == .fitq2;
                    did_ffn_combine_collapse = try self.submitShardedMhcGates(
                        li,
                        true,
                        !attn_ar_mhc_fused,
                        want_ffn_fuse,
                        cur_gates_vas[0..self.ranks.len],
                        cur_prev_gates_vas[0..self.ranks.len],
                        m_tokens,
                        hc,
                        h,
                        eps,
                        res_f32,
                        mc.hc_sinkhorn_iters,
                        mc.hc_eps,
                    );
                }

                for (self.ranks, 0..) |*rk, ri| {
                    // 6. FFN Delayed mHC + router + shared expert
                    const lay = &rk.w.layers[li];
                    const plan = rk.w.tp_plan;
                    const sh_inter_loc = plan.shared_inter_local;
                    const mtl = rk.k.metal;
                    const cur_gates_va = cur_gates_vas[ri];
                    const cur_prev_gates_va = cur_prev_gates_vas[ri];

                    const use_ffn_p1_r25 = (mtl != null and m_tokens <= 8 and mtl.?.mhc_gates_p1_r25 != null);
                    const ffn_need_norm_i8 = (rk.w.quant_mode == .hi2_v6);
                    const trellis_ffn_norm_k: ?hal.KernelDesc = if (!self.is_metal and rk.w.quant_mode == .trellismx) rk.k.trellis_rmsnorm_quant_i8_row else null;
                    const ffn_fused_norm_k: ?hal.KernelDesc = if (mtl) |m_k| m_k.ds41_rmsnorm_fwht_i8 else if (trellis_ffn_norm_k != null) trellis_ffn_norm_k else rk.k.ds41_rmsnorm_fwht_i8;
                    const ffn_fused_norm = (ffn_fused_norm_k != null and (ffn_need_norm_i8 or trellis_ffn_norm_k != null) and res_f32 != 0 and (trellis_ffn_norm_k != null or rk.w.mc.hi2_rot_in <= 128) and (h & 127) == 0 and h <= 5120);
                    const use_router_i8_now = (!self.is_metal and m_tokens >= 32 and self.router_i8_mode != .off and
                        rk.k.router_quant_x_i8 != null and rk.k.router_gemm_i8 != null and
                        lay.gate_i8_va != 0 and lay.gate_sc_va != 0 and rk.router_x_i8_va != 0);
                    const ffn_fuse_router_i8 = ffn_fused_norm and trellis_ffn_norm_k == null and use_router_i8_now and (rk.k.ds41_rmsnorm_fwht_router_i8 != null);
                    const ffn_res_eb: u64 = if (res_f32 != 0) 4 else 2;
                    const ffn_mhc_sub_cap: u32 = if (mtl != null) m_tokens else deriveMhcNormSubChunk(rk.arch_spec_v, m_tokens, hc, h, res_f32 != 0);
                    var ffn_m0: u32 = 0;
                    while (ffn_m0 < m_tokens) : (ffn_m0 += ffn_mhc_sub_cap) {
                        const sm: u32 = @min(ffn_mhc_sub_cap, m_tokens - ffn_m0);
                        const sub_res_va = rk.res_va + @as(u64, ffn_m0) * hc * h * ffn_res_eb;
                        const sub_delta_va = rk.delta_va + @as(u64, ffn_m0) * h * 2;
                        const sub_gates_va = cur_gates_va + @as(u64, ffn_m0) * 24 * 4;
                        const sub_prev_gates_va = cur_prev_gates_va + @as(u64, ffn_m0) * 24 * 4;
                        const sub_layer_in_va = rk.layer_in_va + @as(u64, ffn_m0) * h * ffn_res_eb;
                        const sub_norm_va = rk.norm_out_va + @as(u64, ffn_m0) * h * 2;
                        const sub_x_i8_va = rk.x_i8_va + @as(u64, ffn_m0) * h;
                        const sub_x_sc_va = rk.x_sc_va + @as(u64, ffn_m0) * 4;

                        if (!attn_ar_mhc_fused and !shard_mhc_ffn) {
                            const mhc_gy = if (self.is_metal) (h + 255) / 256 else (h + 511) / 512;
                            try self.sub(rk, rk.k.mhc_combine, .{ sm, mhc_gy, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
                                .res_va = sub_res_va,
                                .delta_va = sub_delta_va,
                                .gates_va = sub_gates_va,
                                .m_tokens = sm,
                                .hidden = h,
                                .res_is_f32 = res_f32,
                                .pad0 = 0,
                            });
                        }

                        const ffn_mhc_args = abi.Hix2Ds41MhcGatesSplitArgs{
                            .res_va = sub_res_va,
                            .fn_va = lay.hc_ffn.fn_va,
                            .base_va = lay.hc_ffn.base_va,
                            .scale_va = lay.hc_ffn.scale_va,
                            .part_va = rk.mhc_part_va,
                            .out_gates_va = sub_prev_gates_va,
                            .m_tokens = sm,
                            .hidden = h,
                            .n_chunks = if (use_ffn_p1_r25) 8 else 64,
                            .sinkhorn_iters = mc.hc_sinkhorn_iters,
                            .hc_eps = mc.hc_eps,
                            .rms_eps = eps,
                            .res_is_f32 = res_f32,
                            .pad0 = 0,
                        };
                        const ffn_p1_pre_mix = (!shard_mhc_ffn and !ffn_fused_norm and !use_ffn_p1_r25 and !(mtl != null and sm >= 64 and mtl.?.mhc_gates_pf_nax != null and mtl.?.mhc_gates_pf_sq_p2 != null) and rk.k.mhc_gates_p1_pre_mix != null);
                        const pair_norm = ffn_p1_pre_mix and !ffn_fuse_router_i8 and !self.is_metal and
                            h == 5120 and (sm > 24 or util.env.fitq2_preset.active == .off or (sm >= 2 and self.fitq2_gate_norm)) and rk.k.gate_norm != null;
                        if (!shard_mhc_ffn) {
                            if (mtl != null and sm >= 64 and mtl.?.mhc_gates_pf_nax != null and mtl.?.mhc_gates_pf_sq_p2 != null) {
                                try self.sub(rk, mtl.?.mhc_gates_pf_nax.?, .{ 1, (sm + 15) / 16, 1 }, .{ 128, 1, 1 }, ffn_mhc_args);
                                try self.sub(rk, mtl.?.mhc_gates_pf_sq_p2.?, .{ sm, 1, 1 }, .{ 256, 1, 1 }, ffn_mhc_args);
                            } else if (use_ffn_p1_r25) {
                                try self.sub(rk, mtl.?.mhc_gates_p1_r25.?, .{ sm, 25, 8 }, .{ 128, 1, 1 }, ffn_mhc_args);
                                try self.sub(rk, rk.k.mhc_gates_p2, .{ sm, 1, 1 }, .{ 32, 1, 1 }, ffn_mhc_args);
                            } else if (ffn_p1_pre_mix) {
                                try self.sub(rk, rk.k.mhc_gates_p1_pre_mix.?, .{ sm, 64, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41MhcGatesPreMixArgs{
                                    .res_va = sub_res_va,
                                    .fn_va = lay.hc_ffn.fn_va,
                                    .base_va = lay.hc_ffn.base_va,
                                    .scale_va = lay.hc_ffn.scale_va,
                                    .part_va = rk.mhc_part_va,
                                    .out_gates_va = sub_prev_gates_va,
                                    .prev_gates_va = sub_gates_va,
                                    .out_va = sub_layer_in_va,
                                    .m_tokens = sm,
                                    .hidden = h,
                                    .n_chunks = 64,
                                    .sinkhorn_iters = mc.hc_sinkhorn_iters,
                                    .hc_eps = mc.hc_eps,
                                    .rms_eps = eps,
                                    .has_prev = 1,
                                    .io_flags = if (res_f32 != 0) 3 else 0,
                                });
                                if (!pair_norm) try self.sub(rk, rk.k.mhc_gates_p2, .{ sm, 1, 1 }, .{ 32, 1, 1 }, ffn_mhc_args);
                            } else {
                                try self.submitMhcGatesP1AndP2(rk, sm, ffn_mhc_args);
                            }
                        }
                        if (ffn_fuse_router_i8) {
                            try self.sub(rk, rk.k.ds41_rmsnorm_fwht_router_i8.?, .{ sm, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormFwhtRouterArgs{
                                .x_va = sub_res_va,
                                .w_va = lay.ffn_norm_va,
                                .out_f16_va = if (rk.w.has_offloaded_moe) sub_norm_va else 0,
                                .out_i8_va = sub_x_i8_va,
                                .out_sc_va = sub_x_sc_va,
                                .out_router_i8_va = rk.router_x_i8_va + @as(u64, ffn_m0) * h,
                                .out_router_sc_va = rk.router_x_sc_va + @as(u64, ffn_m0) * 4,
                                .prev_gates_va = sub_gates_va,
                                .m_tokens = sm,
                                .hidden = h,
                                .in_stride = 4 * h,
                                .w_is_bf16 = @intFromBool(lay.ffn_norm_is_bf16),
                                .in_is_f32 = 2,
                                .rot_in = rk.w.mc.hi2_rot_in,
                                .col_off = 0,
                                .seed = rk.w.mc.hi2_col_seed,
                                .eps = eps,
                                .has_prev = 1,
                            });
                        } else if (ffn_fused_norm) {
                            try self.sub(rk, ffn_fused_norm_k.?, .{ sm, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormFwhtArgs{
                                .x_va = sub_res_va,
                                .w_va = lay.ffn_norm_va,
                                .out_f16_va = sub_norm_va,
                                .out_i8_va = sub_x_i8_va,
                                .out_sc_va = sub_x_sc_va,
                                .prev_gates_va = sub_gates_va,
                                .m_tokens = sm,
                                .hidden = h,
                                .in_stride = 4 * h,
                                .w_is_bf16 = @intFromBool(lay.ffn_norm_is_bf16),
                                .in_is_f32 = 2,
                                .rot_in = if (trellis_ffn_norm_k != null) 0 else rk.w.mc.hi2_rot_in,
                                .col_off = 0,
                                .seed = if (trellis_ffn_norm_k != null) 0 else rk.w.mc.hi2_col_seed,
                                .eps = eps,
                                .has_prev = 1,
                            });
                        } else {
                            if (did_ffn_combine_collapse) {
                                // Already fused into submitShardedMhcGates mhc_combine_collapse.
                            } else if (!ffn_p1_pre_mix and !self.is_metal and res_f32 != 0 and h == 5120) {
                                try self.sub(rk, rk.k.mhc_collapse, .{ sm, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCollapseArgs{
                                    .res_va = sub_res_va,
                                    .prev_gates_va = sub_gates_va,
                                    .norm_w_va = lay.ffn_norm_va,
                                    .out_va = sub_norm_va,
                                    .m_tokens = sm,
                                    .hidden = h,
                                    .has_prev = 1,
                                    .w_is_bf16 = @intFromBool(lay.ffn_norm_is_bf16),
                                    .rms_eps = eps,
                                    .res_is_f32 = res_f32,
                                });
                            } else {
                                if (!ffn_p1_pre_mix) {
                                    const mhc_gy = if (self.is_metal) (h + 255) / 256 else (h + 1023) / 1024;
                                    try self.sub(rk, rk.k.mhc_pre_mix, .{ sm, mhc_gy, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
                                        .res_va = sub_res_va,
                                        .prev_gates_va = sub_gates_va,
                                        .out_va = sub_layer_in_va,
                                        .m_tokens = sm,
                                        .hidden = h,
                                        .has_prev = 1,
                                        .io_flags = if (res_f32 != 0) 3 else 0,
                                    });
                                }
                                const norm_args = abi.Hix2Ds41RmsNormArgs{
                                    .x_va = sub_layer_in_va,
                                    .w_va = lay.ffn_norm_va,
                                    .out_va = sub_norm_va,
                                    .m_tokens = sm,
                                    .hidden = h,
                                    .in_stride = h,
                                    .out_stride = h,
                                    .w_is_bf16 = @intFromBool(lay.ffn_norm_is_bf16),
                                    .in_is_f32 = res_f32,
                                    .out_is_f32 = 0,
                                    .eps = eps,
                                };
                                if (pair_norm) {
                                    try self.submitGateNorm(rk, GateNormArgs{
                                        .gates = ffn_mhc_args,
                                        .norm = norm_args,
                                    }, self.fitq2_check_index and (li == 2 or li == 20 or li == 39));
                                } else {
                                    try self.sub(rk, rk.k.rmsnorm, .{ sm, 1, 1 }, .{ 256, 1, 1 }, norm_args);
                                }
                            }
                            try self.quantizeAct(rk, sub_norm_va, sm, h, sub_x_i8_va, sub_x_sc_va);
                        }
                    }
                    const sh_w1 = lay.shared_w1;
                    const sh_w3 = lay.shared_w3;

                    const rt_args = abi.Hix2Ds41RouterSplitArgs{
                        .x_va = rk.norm_out_va,
                        .gate_w_va = lay.gate_w_va,
                        .gate_bias_va = lay.gate_bias_va,
                        .scores_va = rk.router_sc_va,
                        .choices_va = rk.router_ch_va,
                        .out_eids_va = rk.eids_va,
                        .out_weights_va = rk.eweights_va,
                        .m_tokens = m_tokens,
                        .hidden = h,
                        .n_experts = ne,
                        .top_k = tk,
                        .w_is_bf16 = @intFromBool(lay.gate_w_is_bf16),
                        .scoring_sqrtsoftplus = @intFromBool(mc.scoring_func_sqrtsoftplus),
                        .norm_topk_prob = @intFromBool(mc.norm_topk_prob),
                        .routed_scaling_factor = mc.routed_scaling_factor,
                    };
                    if (mtl != null and m_tokens >= 64 and mtl.?.router_pf_nax != null and mtl.?.router_p2_raw != null) {
                        try self.sub(rk, mtl.?.router_pf_nax.?, .{ (ne + 63) / 64, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, rt_args);
                        try self.sub(rk, mtl.?.router_p2_raw.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, rt_args);
                    } else if (use_router_i8_now) {
                        const reuse_trellis_x_i8 = (rk.w.quant_mode == .trellismx);
                        if (!ffn_fuse_router_i8 and !reuse_trellis_x_i8) {
                            try self.sub(rk, rk.k.router_quant_x_i8.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormFwhtArgs{
                                .x_va = rk.norm_out_va,
                                .w_va = 0,
                                .out_f16_va = 0,
                                .out_i8_va = rk.router_x_i8_va,
                                .out_sc_va = rk.router_x_sc_va,
                                .prev_gates_va = 0,
                                .m_tokens = m_tokens,
                                .hidden = h,
                                .in_stride = h,
                                .w_is_bf16 = 0,
                                .in_is_f32 = 0,
                                .rot_in = 0,
                                .col_off = 0,
                                .seed = 0,
                                .eps = 0.0,
                                .has_prev = 0,
                            });
                        }
                        try self.sub(rk, rk.k.router_gemm_i8.?, .{ (ne + 127) / 128, (m_tokens + 63) / 64, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RouterGemmI8Args{
                            .x_i8_va = if (reuse_trellis_x_i8) rk.x_i8_va else rk.router_x_i8_va,
                            .x_sc_va = if (reuse_trellis_x_i8) rk.x_sc_va else rk.router_x_sc_va,
                            .gate_i8_va = lay.gate_i8_va,
                            .gate_sc_va = lay.gate_sc_va,
                            .gate_bias_va = lay.gate_bias_va,
                            .scores_va = rk.router_sc_va,
                            .choices_va = rk.router_ch_va,
                            .m_tokens = m_tokens,
                            .hidden = h,
                            .n_experts = ne,
                            .scoring_sqrtsoftplus = @intFromBool(mc.scoring_func_sqrtsoftplus),
                            .pad0 = 0,
                            .pad1 = 0,
                        });
                        try self.sub(rk, rk.k.router_p2, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, rt_args);
                    } else if (!self.is_metal and m_tokens >= 32 and rk.k.router_gemm_bf16 != null) {
                        try self.sub(rk, rk.k.router_gemm_bf16.?, .{ (ne + 63) / 64, (m_tokens + 31) / 32, 1 }, .{ 256, 1, 1 }, rt_args);
                        try self.sub(rk, rk.k.router_p2, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, rt_args);
                    } else {
                        try self.sub(rk, rk.k.router_p1, .{ (ne + 7) / 8, m_tokens, 1 }, .{ 256, 1, 1 }, rt_args);
                        try self.sub(rk, rk.k.router_p2, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, rt_args);
                    }
                    if (do_prof and ri == 0) try profTick.tick(self, &p_acc, 6, &t_ph, use_gpu_ts, all_ranks, &ts_len);

                    const cpu_tail_eligible = (!fitq2_stage and span_mode == .full and !self.is_metal and
                        self.fitq2_cpu_tail != null and !self.fitq2_cpu_tail.?.auto_disabled and
                        self.ranks.len >= 1 and self.ranks.len <= Fitq2CpuTailState.MAX_RANKS and
                        self.ranks.len <= self.fitq2_cpu_tail.?.max_ranks and
                        lay.experts == .fitq2 and m_tokens >= 1 and m_tokens <= 8 and pairs <= 48 and
                        (h % cold_expert_v7.FITQ2_A8_BLOCK_SIZE) == 0 and
                        (self.ranks[0].w.tp_plan.moe_inter_local % cold_expert_v7.FITQ2_A8_BLOCK_SIZE) == 0);
                    if (!fitq2_stage and !cpu_tail_eligible and parity_graph == null and self.fitq2_stage_min_uses != 0 and m_tokens >= 2 and (m_tokens <= 8 or self.fitq2_joint16 or (util.env.fitq2_preset.active == .off and m_tokens <= 21)) and
                        (pairs <= fitq2_experts.DecodeStage.max_pairs or (self.fitq2_joint16 and pairs <= 144)) and lay.experts == .fitq2)
                    {
                        const bank = lay.experts.fitq2;
                        if (rk.fitq2_stage_overlap) |overlap| {
                            if (bank.cold_pages_va != 0) {
                                const pager = rk.w.fitq2_pager.?;
                                if (pager.idlePrefillBank()) |loan| {
                                    const routes_va = if (bank.ep_world > 1)
                                        try self.filterExpertParallelRoutes(rk, pairs, ne, bank.ep_rank, bank.ep_world)
                                    else
                                        rk.eids_va;
                                    if (util.env.fitq2_preset.active == .off) {
                                        const stage = rk.fitq2_decode_stage.?;
                                        staged_banks[ri] = try overlap.begin(self.device, rk.q, li, stage, bank, loan, routes_va, pairs);
                                        if (stage.wouldClobberLoanCache(pairs, loan.slots, bank.loan_cache_layer)) {
                                            pager.invalidatePrefillBankLoanCache();
                                        }
                                    } else {
                                        const preserve = self.fitq2_preserve_hot and self.ranks.len == 4 and
                                            self.device.gfxTarget(rk.dev_idx) == hal.parseGfxTarget("gfx1030") and
                                            self.fitq2_adaptive_loan and !self.fitq2_frequency and bank.packed_loan != null and
                                            bank.packed_loan.?.untouched(loan.slot_bytes, bank.n_experts_local);
                                        if (preserve) self.fitq2_preserved[ri] |= @as(u64, 1) << @intCast(li);
                                        const ev_delta = self.pollFitq2EvDelta();
                                        const stage_opts = fitq2_experts.gateDecodeStageOptions(.{
                                            .min_uses = self.fitq2_stage_min_uses,
                                            .sample = decode_profile and use_gpu_ts,
                                            .mask_copy = self.fitq2_mask_copy,
                                            .copy_blocks = if (self.ranks.len == 4 and self.device.gfxTarget(rk.dev_idx) == hal.parseGfxTarget("gfx1030")) self.fitq2_copy_blocks else 16,
                                            .pipelined_copy = self.fitq2_pipelined_copy,
                                            .gate_first = self.fitq2_gate_first and self.ranks.len == 4,
                                            .limit_gate = self.fitq2_limit_gate,
                                            .verify_pipe = self.fitq2_verify_pipe and fitq2_experts.verifyPipeEligible(
                                                self.ranks.len,
                                                self.device.gfxTarget(rk.dev_idx) == hal.parseGfxTarget("gfx1030"),
                                                m_tokens,
                                                self.fitq2_gate_first,
                                                decode_profile and self.fitq_trace == null,
                                                self.fitq2_mask_copy,
                                            ),
                                            .adaptive_loan = self.fitq2_adaptive_loan,
                                            .preserve_hot = preserve,
                                            .kv_pages = self.kvPages(ri, li),
                                            .frequency = self.fitq2_frequency and self.fitq2_adaptive_loan and self.ranks.len == 4 and self.device.gfxTarget(rk.dev_idx) == hal.parseGfxTarget("gfx1030"),
                                        }, 0, 1, ev_delta);
                                        staged_banks[ri] = try overlap.beginWithOptions(self.device, rk.q, li, rk.fitq2_decode_stage.?, bank, loan, routes_va, pairs, stage_opts);
                                        // Grouped GEMV writes only its selected pair positions. Keep the
                                        // original routes and weights for the final ordered reduction.
                                        // Both large-prefill sort buffers are idle for verification.
                                        if (self.fitq2_resident_first and self.ranks.len == 4 and self.fitq2_compact_groups and
                                            !self.fitq2_gate_first and rk.k.qwen4_moe_group_small_m != null and
                                            rk.fitq2_decode_stage.?.partition_kernel != null)
                                        {
                                            try rk.fitq2_decode_stage.?.partition(self.device, rk.q, bank, routes_va, rk.moe_sorted_ids_va, rk.moe_cta_info_va, pairs);
                                            try self.submitRdnaRoutedMoeDispatch(rk, lay, m_tokens, tk, plan.moe_inter_local, h, mc.swiglu_limit, rk.moe_sorted_ids_va, bank.n_experts_local, pairs, false, bank);
                                            cold_routes[ri] = rk.moe_cta_info_va;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (plan.shared_active and span_mode == .full) {
                        const sw1 = sh_w1.?;
                        const sw3 = sh_w3.?;
                        const sw2 = lay.shared_w2.?;
                        if (self.is_metal and rk.mk_opt != null and sw1 == .mxfp8 and sw3 == .mxfp8 and
                            sw1.mxfp8.scale_mode == abi.HIX2_MXFP_SCALE_UE8M0_32 and sw3.mxfp8.scale_mode == abi.HIX2_MXFP_SCALE_UE8M0_32 and
                            mtp_mod.canUseMxfp8W13Swiglu(&rk.mk_opt.?, sw1.mxfp8.toMtpMat(false), sw3.mxfp8.toMtpMat(false), m_tokens, rk.norm_out_va))
                        {
                            const mk_p = &rk.mk_opt.?;
                            const m1w = sw1.mxfp8.toMtpMat(false);
                            const m3w = sw3.mxfp8.toMtpMat(false);
                            const sw_k = if (m_tokens == 1) mk_p.mxfp8_w13_swiglu_m8_w1.? else mk_p.mxfp8_w13_swiglu_m8.?;
                            const sw_gx: u32 = if (m_tokens == 1) sh_inter_loc else (sh_inter_loc + 3) / 4;
                            const sw_bx: u32 = if (m_tokens == 1) 32 else 128;
                            try self.sub(rk, sw_k, .{ sw_gx, 1, 1 }, .{ sw_bx, 1, 1 }, mtp_mod.buildMxfp8W13SwigluArgs(m1w, m3w, rk.norm_out_va, m_tokens, rk.gate_buf_va, mc.swiglu_limit));
                            try self.submitMat(rk, sw2, rk.gate_buf_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.shared_out_va);
                        } else if (mtl != null and rk.w.quant_mode == .hi2_v6 and m_tokens == 1 and !lay.shared_w13_has_cb3 and lay.shared_w13_descs_va != 0) {
                            const sh_args = abi.Hix2V5GemvA8Args{
                                .x_i8_va = rk.x_i8_va,
                                .x_sc_va = rk.x_sc_va,
                                .desc_va = lay.shared_w13_descs_va,
                                .router_ids_va = 0,
                                .out_va = rk.gate_buf_va,
                                .m_tokens = 2,
                                .out_stride = sh_inter_loc,
                                .expert_mod = 2,
                                .x_src_div = 2,
                                .out_f32 = 0,
                                .use_slc = 0,
                            };
                            const sh_both_p8 = sw1 == .hi2v6 and sw3 == .hi2v6 and
                                (sw1.hi2v6.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
                                (sw3.hi2v6.desc.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and
                                sw1.hi2v6.desc.uniform_cid == 23 and sw3.hi2v6.desc.uniform_cid == 23 and
                                sw1.hi2v6.desc.blk_k == 0 and sw3.hi2v6.desc.blk_k == 0;
                            const sh_both_coal = sw1 == .hi2v6 and sw3 == .hi2v6 and
                                self.isSoaCoalDesc(sw1.hi2v6.desc) and self.isSoaCoalDesc(sw3.hi2v6.desc);
                            const m1_sh = if (sh_both_p8)
                                self.selectM1KernelForDesc(rk, sw1.hi2v6.desc, true)
                            else if (sh_both_coal and mtl.?.v6_gemv_a8_dsv41_soa_coal != null)
                                M1KernelSel{ .kd = mtl.?.v6_gemv_a8_dsv41_soa_coal.?, .blk = .{ 256, 1, 1 } }
                            else
                                self.selectM1Kernel(rk, !lay.shared_w13_has_cb3);
                            try self.sub(rk, m1_sh.kd, .{ (sh_inter_loc + m1_sh.row_div - 1) / m1_sh.row_div, 2, 1 }, m1_sh.blk, sh_args);
                            try self.sub(rk, rk.k.clamped_swiglu, .{ (m_tokens * sh_inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                                .gate_va = rk.gate_buf_va,
                                .up_va = rk.gate_buf_va + @as(u64, m_tokens) * sh_inter_loc * 2,
                                .out_va = rk.gate_buf_va,
                                .n_rows = m_tokens,
                                .inter_dim = sh_inter_loc,
                                .in_stride = sh_inter_loc,
                                .out_stride = sh_inter_loc,
                                .limit = mc.swiglu_limit,
                                .pad0 = 0,
                            });
                            if (sw2 == .i8_blk and sw2.i8_blk.orig_cols != 0) {
                                try self.quantizeActPadded(rk, rk.gate_buf_va, m_tokens, sh_inter_loc, 0, sw2.i8_blk.cols, rk.x_i8_alt_va, rk.x_sc_alt_va);
                            } else {
                                try self.quantizeActWithOff(rk, rk.gate_buf_va, m_tokens, sh_inter_loc, sw2.colOff(), rk.x_i8_alt_va, rk.x_sc_alt_va);
                            }
                            try self.submitMat(rk, sw2, rk.gate_buf_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.shared_out_va);
                        } else if (!self.is_metal and rk.w.quant_mode == .hi2_v6 and rk.k.ds41_clamped_swiglu_fwht_i8 != null and (sh_inter_loc & 127) == 0 and rk.w.mc.hi2_rot_in <= 128) {
                            try self.submitMat(rk, sw1, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.gate_buf_va);
                            try self.submitMat(rk, sw3, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.up_buf_va);
                            if (sh_inter_loc <= 512 and rk.k.ds41_clamped_swiglu_fwht_i8_w32 != null) {
                                try self.sub(rk, rk.k.ds41_clamped_swiglu_fwht_i8_w32.?, .{ (m_tokens + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluFwhtArgs{
                                    .gate_va = rk.gate_buf_va,
                                    .up_va = rk.up_buf_va,
                                    .out_i8_va = rk.x_i8_alt_va,
                                    .out_sc_va = rk.x_sc_alt_va,
                                    .n_rows = m_tokens,
                                    .inter_dim = sh_inter_loc,
                                    .in_stride = sh_inter_loc,
                                    .rot_in = rk.w.mc.hi2_rot_in,
                                    .col_off = sw2.colOff(),
                                    .seed = rk.w.mc.hi2_col_seed,
                                    .limit = mc.swiglu_limit,
                                    .pad0 = 0,
                                });
                            } else if (rk.k.ds41_clamped_swiglu_fwht_i8_cta != null) {
                                try self.sub(rk, rk.k.ds41_clamped_swiglu_fwht_i8_cta.?, .{ m_tokens, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41ClampedSwigluFwhtCtaArgs{
                                    .gate_va = rk.gate_buf_va,
                                    .up_va = rk.up_buf_va,
                                    .out_i8_va = rk.x_i8_alt_va,
                                    .out_sc_va = rk.x_sc_alt_va,
                                    .sorted_ids_va = 0,
                                    .cta_info_va = 0,
                                    .num_ctas_va = 0,
                                    .n_rows = m_tokens,
                                    .inter_dim = sh_inter_loc,
                                    .in_stride = sh_inter_loc,
                                    .rot_in = rk.w.mc.hi2_rot_in,
                                    .col_off = sw2.colOff(),
                                    .seed = rk.w.mc.hi2_col_seed,
                                    .limit = mc.swiglu_limit,
                                    .pad0 = 0,
                                    .w2_descs_va = 0,
                                    .expert_mod = 0,
                                    .pad1 = 0,
                                });
                            } else {
                                try self.sub(rk, rk.k.ds41_clamped_swiglu_fwht_i8.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluFwhtArgs{
                                    .gate_va = rk.gate_buf_va,
                                    .up_va = rk.up_buf_va,
                                    .out_i8_va = rk.x_i8_alt_va,
                                    .out_sc_va = rk.x_sc_alt_va,
                                    .n_rows = m_tokens,
                                    .inter_dim = sh_inter_loc,
                                    .in_stride = sh_inter_loc,
                                    .rot_in = rk.w.mc.hi2_rot_in,
                                    .col_off = sw2.colOff(),
                                    .seed = rk.w.mc.hi2_col_seed,
                                    .limit = mc.swiglu_limit,
                                    .pad0 = 0,
                                });
                            }
                            try self.submitMat(rk, sw2, rk.gate_buf_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.shared_out_va);
                        } else if (!self.is_metal and rk.w.quant_mode == .trellismx and rk.k.trellis_clamped_swiglu_quant_i8_row != null and sw2 == .i8_blk) {
                            try self.submitMat(rk, sw1, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.gate_buf_va);
                            try self.submitMat(rk, sw3, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.up_buf_va);
                            try self.sub(rk, rk.k.trellis_clamped_swiglu_quant_i8_row.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluFwhtArgs{
                                .gate_va = rk.gate_buf_va,
                                .up_va = rk.up_buf_va,
                                .out_i8_va = rk.x_i8_alt_va,
                                .out_sc_va = rk.x_sc_alt_va,
                                .n_rows = m_tokens,
                                .inter_dim = sh_inter_loc,
                                .in_stride = sh_inter_loc,
                                .rot_in = 0,
                                .col_off = if (sw2.i8_blk.orig_cols != 0) sw2.i8_blk.cols else 0,
                                .seed = 0,
                                .limit = mc.swiglu_limit,
                                .pad0 = 0,
                            });
                            try self.submitMat(rk, sw2, rk.gate_buf_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.shared_out_va);
                        } else if (!self.is_metal and sw1 == .fitq2 and sw3 == .fitq2 and sw2 == .fitq2 and
                            rk.dense_fitq2 != null and rk.dense_fitq2.?.kernels.clamped_swiglu_quant_a8_blk128 != null and
                            sw1.fitq2.desc.r_total == sh_inter_loc and sw3.fitq2.desc.r_total == sh_inter_loc and
                            sw2.fitq2.desc.k_cols == sh_inter_loc and
                            sw1.fitq2.desc.rot_out <= 128 and sw3.fitq2.desc.rot_out == sw1.fitq2.desc.rot_out and
                            sw1.fitq2.desc.out_signs_va == sw3.fitq2.desc.out_signs_va and
                            sw2.fitq2.desc.rot_in <= 128)
                        {
                            // Fuse sh_w1/sh_w3 output unrot + clamped SwiGLU + sh_w2 input quant into 1 kernel
                            // and share sh_w1/sh_w3 input quant + run sh_w3 concurrently on disjoint twopass slices.
                            try self.submitSharedFitq2Fused(rk, sw1.fitq2, sw3.fitq2, sw2.fitq2, h, sh_inter_loc, m_tokens, mc.swiglu_limit, self.span_shared_predecoded);
                        } else {
                            if (!try self.tryPairIssue(rk, sw1, sw3, rk.norm_out_va, rk.gate_buf_va, rk.up_buf_va, m_tokens)) {
                                try self.submitMat(rk, sw1, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.gate_buf_va);
                                if (sw1 == .fitq2 and sw3 == .fitq2 and
                                    sw1.fitq2.desc.sign_in_va == sw3.fitq2.desc.sign_in_va and
                                    sw1.fitq2.desc.k_cols == sw3.fitq2.desc.k_cols and
                                    sw1.fitq2.desc.rot_in == sw3.fitq2.desc.rot_in)
                                {
                                    const up = sw3.fitq2;
                                    const st = if (rk.dense_fitq2) |*state| state else return error.MissingFitq2Kernels;
                                    try self.submitFitq2Phase(rk, up, &st.kernels, st.scratch, rk.norm_out_va, up.desc.k_cols, rk.up_buf_va, up.desc.r_total, m_tokens, true, .full, true);
                                } else {
                                    try self.submitMat(rk, sw3, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.up_buf_va);
                                }
                            }
                            try self.sub(rk, rk.k.clamped_swiglu, .{ (m_tokens * sh_inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                                .gate_va = rk.gate_buf_va,
                                .up_va = rk.up_buf_va,
                                .out_va = rk.gate_buf_va,
                                .n_rows = m_tokens,
                                .inter_dim = sh_inter_loc,
                                .in_stride = sh_inter_loc,
                                .out_stride = sh_inter_loc,
                                .limit = mc.swiglu_limit,
                                .pad0 = 0,
                            });
                            if (sw2 == .i8_blk and sw2.i8_blk.orig_cols != 0) {
                                try self.quantizeActPadded(rk, rk.gate_buf_va, m_tokens, sh_inter_loc, 0, sw2.i8_blk.cols, rk.x_i8_alt_va, rk.x_sc_alt_va);
                            } else {
                                try self.quantizeActWithOff(rk, rk.gate_buf_va, m_tokens, sh_inter_loc, sw2.colOff(), rk.x_i8_alt_va, rk.x_sc_alt_va);
                            }
                            try self.submitMat(rk, sw2, rk.gate_buf_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.shared_out_va);
                        }
                    }
                }
            } // end span_mode != .phase_b

            if (span_mode == .phase_a) continue;

            if (span_mode == .phase_b) {
                // Recompute FFN pre_mix + rmsnorm (+ quantizeAct for non-FITQ2) and run shared_expert
                // from the saved span_res / span_gates tensors so no intermediate activations live in VRAM.
                for (self.ranks, 0..) |*rk, ri| {
                    const lay = &rk.w.layers[li];
                    const plan = rk.w.tp_plan;
                    const sh_inter_loc = plan.shared_inter_local;
                    const cur_gates_va = cur_gates_vas[ri];
                    const ffn_res_eb: u64 = if (res_f32 != 0) 4 else 2;
                    const ffn_mhc_sub_cap: u32 = if (rk.k.metal != null) m_tokens else deriveMhcNormSubChunk(rk.arch_spec_v, m_tokens, hc, h, res_f32 != 0);
                    var ffn_m0: u32 = 0;
                    while (ffn_m0 < m_tokens) : (ffn_m0 += ffn_mhc_sub_cap) {
                        const sm: u32 = @min(ffn_mhc_sub_cap, m_tokens - ffn_m0);
                        const sub_res_va = rk.res_va + @as(u64, ffn_m0) * hc * h * ffn_res_eb;
                        const sub_gates_va = cur_gates_va + @as(u64, ffn_m0) * 24 * 4;
                        const sub_layer_in_va = rk.layer_in_va + @as(u64, ffn_m0) * h * ffn_res_eb;
                        const sub_norm_va = rk.norm_out_va + @as(u64, ffn_m0) * h * 2;
                        const sub_x_i8_va = rk.x_i8_va + @as(u64, ffn_m0) * h;
                        const sub_x_sc_va = rk.x_sc_va + @as(u64, ffn_m0) * 4;
                        if (!self.is_metal and res_f32 != 0 and h == 5120) {
                            try self.sub(rk, rk.k.mhc_collapse, .{ sm, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCollapseArgs{
                                .res_va = sub_res_va,
                                .prev_gates_va = sub_gates_va,
                                .norm_w_va = lay.ffn_norm_va,
                                .out_va = sub_norm_va,
                                .m_tokens = sm,
                                .hidden = h,
                                .has_prev = 1,
                                .w_is_bf16 = @intFromBool(lay.ffn_norm_is_bf16),
                                .rms_eps = eps,
                                .res_is_f32 = res_f32,
                            });
                        } else {
                            const mhc_gy = if (self.is_metal) (h + 255) / 256 else (h + 1023) / 1024;
                            try self.sub(rk, rk.k.mhc_pre_mix, .{ sm, mhc_gy, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
                                .res_va = sub_res_va,
                                .prev_gates_va = sub_gates_va,
                                .out_va = sub_layer_in_va,
                                .m_tokens = sm,
                                .hidden = h,
                                .has_prev = 1,
                                .io_flags = if (res_f32 != 0) 3 else 0,
                            });
                            try self.sub(rk, rk.k.rmsnorm, .{ sm, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
                                .x_va = sub_layer_in_va,
                                .w_va = lay.ffn_norm_va,
                                .out_va = sub_norm_va,
                                .m_tokens = sm,
                                .hidden = h,
                                .in_stride = h,
                                .out_stride = h,
                                .w_is_bf16 = @intFromBool(lay.ffn_norm_is_bf16),
                                .in_is_f32 = res_f32,
                                .out_is_f32 = 0,
                                .eps = eps,
                            });
                        }
                        if (rk.w.quant_mode != .fitq2) {
                            try self.quantizeAct(rk, sub_norm_va, sm, h, sub_x_i8_va, sub_x_sc_va);
                        }
                    }
                    if (plan.shared_active) {
                        const sw1 = lay.shared_w1.?;
                        const sw3 = lay.shared_w3.?;
                        const sw2 = lay.shared_w2.?;
                        if (!self.is_metal and sw1 == .fitq2 and sw3 == .fitq2 and sw2 == .fitq2 and
                            rk.dense_fitq2 != null and rk.dense_fitq2.?.kernels.clamped_swiglu_quant_a8_blk128 != null and
                            sw1.fitq2.desc.r_total == sh_inter_loc and sw3.fitq2.desc.r_total == sh_inter_loc and
                            sw2.fitq2.desc.k_cols == sh_inter_loc and
                            sw1.fitq2.desc.rot_out <= 128 and sw3.fitq2.desc.rot_out == sw1.fitq2.desc.rot_out and
                            sw1.fitq2.desc.out_signs_va == sw3.fitq2.desc.out_signs_va and
                            sw2.fitq2.desc.rot_in <= 128)
                        {
                            try self.submitSharedFitq2Fused(rk, sw1.fitq2, sw3.fitq2, sw2.fitq2, h, sh_inter_loc, m_tokens, mc.swiglu_limit, self.span_shared_predecoded);
                        } else {
                            try self.submitMat(rk, sw1, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.gate_buf_va);
                            try self.submitMat(rk, sw3, rk.norm_out_va, rk.x_i8_va, rk.x_sc_va, m_tokens, rk.up_buf_va);
                            try self.sub(rk, rk.k.clamped_swiglu, .{ (m_tokens * sh_inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                                .gate_va = rk.gate_buf_va,
                                .up_va = rk.up_buf_va,
                                .out_va = rk.gate_buf_va,
                                .n_rows = m_tokens,
                                .inter_dim = sh_inter_loc,
                                .in_stride = sh_inter_loc,
                                .out_stride = sh_inter_loc,
                                .limit = mc.swiglu_limit,
                                .pad0 = 0,
                            });
                            if (sw2 == .i8_blk and sw2.i8_blk.orig_cols != 0) {
                                try self.quantizeActPadded(rk, rk.gate_buf_va, m_tokens, sh_inter_loc, 0, sw2.i8_blk.cols, rk.x_i8_alt_va, rk.x_sc_alt_va);
                            } else {
                                try self.quantizeActWithOff(rk, rk.gate_buf_va, m_tokens, sh_inter_loc, sw2.colOff(), rk.x_i8_alt_va, rk.x_sc_alt_va);
                            }
                            try self.submitMat(rk, sw2, rk.gate_buf_va, rk.x_i8_alt_va, rk.x_sc_alt_va, m_tokens, rk.shared_out_va);
                        }
                    }
                }
            }

            // 7. Routed MoE
            if (do_prof) try profTick.tick(self, &p_acc, 7, &t_ph, use_gpu_ts, all_ranks, &ts_len);
            if (ep_sample_toks > 0) {
                if (self.expert_profile_sampler) |*ep| {
                    // Copy raw router IDs before offloaded HI2/MXFP wave staging overwrites rk0.eids_s.
                    const rk0_ep = &self.ranks[0];
                    const n_bytes: usize = @as(usize, ep_sample_toks) * @as(usize, ep.top_k) * @sizeOf(u32);
                    const dst_va = ep.dev_buf.va + @as(u64, li) * ep.layer_stride_elems * @sizeOf(u32);
                    try self.device.submitCopyAsync(rk0_ep.q, dst_va, rk0_ep.eids_va, n_bytes, null);
                }
            }
            const lay0 = &self.ranks[0].w.layers[li];
            const need_wave_host: bool = switch (lay0.experts) {
                .hi2v6 => |eb| eb.offloaded,
                .mxfp => |eb| eb.offloaded,
                .trellismx, .fitq2 => false,
            };
            if (self.is_metal) {
                const rk = &self.ranks[0];
                const lay = &rk.w.layers[li];
                switch (lay.experts) {
                    .fitq2 => |bank| try self.submitRdnaRoutedMoeDispatch(rk, lay, m_tokens, tk, rk.w.tp_plan.moe_inter_local, h, mc.swiglu_limit, rk.eids_va, bank.n_experts_local, pairs, false, null),
                    .trellismx => |tb| {
                        const inter_loc = tb.w1_rows_local;
                        const max_act_u = @min(pairs, ne);
                        const silu_lim: f32 = if (mc.swiglu_limit > 0.0) mc.swiglu_limit else 10.0;
                        try self.sub(rk, rk.k.trellis_input_boundary_i8.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInputArgs{
                            .x_va = rk.norm_out_va,
                            .suh_va = tb.gate_up_suh_va,
                            .out_i8_va = rk.x_i8_va,
                            .out_sc_va = rk.x_sc_va,
                            .m_tokens = m_tokens,
                            .hidden = h,
                        });
                        try self.sub(rk, rk.k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
                            .eids_va = rk.eids_va,
                            .active_eids_va = rk.moe_act_eids_va,
                            .active_offs_va = rk.moe_act_offs_va,
                            .sorted_pairs_va = rk.moe_sorted_pairs_va,
                            .pairs = pairs,
                            .n_experts = ne,
                        });
                        const use_fast_gemv = (m_tokens == 1 and ne >= tk);
                        const use_verify_2rt = (!use_fast_gemv and m_tokens <= 8);
                        const use_2rt = (use_fast_gemv or use_verify_2rt);
                        const use_bk128_13 = (!use_2rt and (inter_loc & 63) == 0 and (h & 127) == 0);
                        const use_bk128_2 = (!use_2rt and (h & 63) == 0 and (inter_loc & 127) == 0);
                        const can_chunked = (m_tokens >= 9 and rk.k.metal != null and rk.k.metal.?.moe_make_chunks != null and rk.k.trellis_moe_nax_bm64_bk128_chunked != null);
                        const use_chunked_13 = can_chunked and use_bk128_13;
                        const use_chunked_2 = can_chunked and use_bk128_2;
                        const max_chunks: u32 = max_act_u + pairs / 64;
                        if (use_chunked_13 or use_chunked_2) {
                            try self.sub(rk, rk.k.metal.?.moe_make_chunks.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
                                .eids_va = 0,
                                .active_eids_va = rk.moe_chunks_va,
                                .active_offs_va = rk.moe_act_offs_va,
                                .sorted_pairs_va = 0,
                                .pairs = max_act_u,
                                .n_experts = max_chunks,
                            });
                        }
                        const n_blk_13: u32 = if (use_2rt)
                            (((inter_loc + 15) / 16) + 1) / 2
                        else if (use_bk128_13)
                            (inter_loc + 63) / 64
                        else
                            (inter_loc + 127) / 128;
                        const tg_blk_13: [3]u32 = if (use_2rt) .{ 128, 1, 1 } else .{ 256, 1, 1 };
                        if (use_chunked_13) {
                            var mc1 = abi.Hix2Ds41TrellisMoeChunkedArgs{
                                .x_i8_va = rk.x_i8_va,
                                .x_sc_va = rk.x_sc_va,
                                .descs_va = tb.w1_descs_va,
                                .lut_e2m1_va = rk.trellis_lut_e2m1_va,
                                .lut_e4m3_va = rk.trellis_lut_e4m3_va,
                                .active_eids_va = rk.moe_act_eids_va,
                                .active_offs_va = rk.moe_act_offs_va,
                                .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                .chunks_va = rk.moe_chunks_va,
                                .out_va = rk.gate_buf_va,
                                .max_chunks = max_chunks,
                                .out_stride = inter_loc,
                                .expert_mod = tb.n_experts_local,
                                .x_src_div = tk,
                                .x_is_pid = 0,
                                .use_slc = 0,
                            };
                            try self.sub(rk, rk.k.trellis_moe_nax_bm64_bk128_chunked.?, .{ n_blk_13, max_chunks, 1 }, tg_blk_13, mc1);
                            mc1.descs_va = tb.w3_descs_va;
                            mc1.out_va = rk.up_buf_va;
                            try self.sub(rk, rk.k.trellis_moe_nax_bm64_bk128_chunked.?, .{ n_blk_13, max_chunks, 1 }, tg_blk_13, mc1);
                        } else {
                            const k_proj_13 = if (use_fast_gemv)
                                rk.k.trellis_gemv_fast.?
                            else if (use_verify_2rt)
                                rk.k.trellis_gemv_2rt_loop.?
                            else if (use_bk128_13)
                                rk.k.trellis_moe_nax_bm64_bk128.?
                            else
                                rk.k.trellis_moe_nax_bm64_bn128.?;
                            var mb1 = abi.Hix2Ds41TrellisMoeBucketArgs{
                                .x_i8_va = rk.x_i8_va,
                                .x_sc_va = rk.x_sc_va,
                                .descs_va = tb.w1_descs_va,
                                .lut_e2m1_va = rk.trellis_lut_e2m1_va,
                                .lut_e4m3_va = rk.trellis_lut_e4m3_va,
                                .active_eids_va = rk.moe_act_eids_va,
                                .active_offs_va = rk.moe_act_offs_va,
                                .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                .out_va = rk.gate_buf_va,
                                .max_active_u = max_act_u,
                                .out_stride = inter_loc,
                                .expert_mod = tb.n_experts_local,
                                .x_src_div = tk,
                                .x_is_pid = 0,
                                .use_slc = 0,
                            };
                            try self.sub(rk, k_proj_13, .{ n_blk_13, max_act_u, 1 }, tg_blk_13, mb1);
                            mb1.descs_va = tb.w3_descs_va;
                            mb1.out_va = rk.up_buf_va;
                            try self.sub(rk, k_proj_13, .{ n_blk_13, max_act_u, 1 }, tg_blk_13, mb1);
                        }
                        try self.sub(rk, rk.k.trellis_inter_boundary_i8.?, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisInterArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .svh_interleaved_va = tb.svh_interleaved_va,
                            .down_suh_va = tb.down_suh_va,
                            .pre_signs_va = 0,
                            .post_signs_va = 0,
                            .router_ids_va = rk.eids_va,
                            .out_i8_va = rk.x_i8_va,
                            .out_sc_va = rk.x_sc_va,
                            .pairs = pairs,
                            .inter = inter_loc,
                            .n_experts = tb.n_experts_local,
                            .silu_limit = silu_lim,
                        });
                        const n_blk_2: u32 = if (use_2rt)
                            (((h + 15) / 16) + 1) / 2
                        else if (use_bk128_2)
                            (h + 63) / 64
                        else
                            (h + 127) / 128;
                        const tg_blk_2: [3]u32 = if (use_2rt) .{ 128, 1, 1 } else .{ 256, 1, 1 };
                        if (use_chunked_2) {
                            try self.sub(rk, rk.k.trellis_moe_nax_bm64_bk128_chunked.?, .{ n_blk_2, max_chunks, 1 }, tg_blk_2, abi.Hix2Ds41TrellisMoeChunkedArgs{
                                .x_i8_va = rk.x_i8_va,
                                .x_sc_va = rk.x_sc_va,
                                .descs_va = tb.w2_descs_va,
                                .lut_e2m1_va = rk.trellis_lut_e2m1_va,
                                .lut_e4m3_va = rk.trellis_lut_e4m3_va,
                                .active_eids_va = rk.moe_act_eids_va,
                                .active_offs_va = rk.moe_act_offs_va,
                                .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                .chunks_va = rk.moe_chunks_va,
                                .out_va = rk.routed_out_va,
                                .max_chunks = max_chunks,
                                .out_stride = h,
                                .expert_mod = tb.n_experts_local,
                                .x_src_div = 1,
                                .x_is_pid = 1,
                                .use_slc = 0,
                            });
                        } else {
                            const k_proj_2 = if (use_fast_gemv)
                                rk.k.trellis_gemv_fast.?
                            else if (use_verify_2rt)
                                rk.k.trellis_gemv_2rt_loop.?
                            else if (use_bk128_2)
                                rk.k.trellis_moe_nax_bm64_bk128.?
                            else
                                rk.k.trellis_moe_nax_bm64_bn128.?;
                            try self.sub(rk, k_proj_2, .{ n_blk_2, max_act_u, 1 }, tg_blk_2, abi.Hix2Ds41TrellisMoeBucketArgs{
                                .x_i8_va = rk.x_i8_va,
                                .x_sc_va = rk.x_sc_va,
                                .descs_va = tb.w2_descs_va,
                                .lut_e2m1_va = rk.trellis_lut_e2m1_va,
                                .lut_e4m3_va = rk.trellis_lut_e4m3_va,
                                .active_eids_va = rk.moe_act_eids_va,
                                .active_offs_va = rk.moe_act_offs_va,
                                .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                .out_va = rk.routed_out_va,
                                .max_active_u = max_act_u,
                                .out_stride = h,
                                .expert_mod = tb.n_experts_local,
                                .x_src_div = 1,
                                .x_is_pid = 1,
                                .use_slc = 0,
                            });
                        }
                    },
                    .mxfp => |eb| {
                        const inter_loc = eb.w1_rows_local;
                        const mk = rk.mk_opt.?;
                        if (!eb.moe_resident) try self.resolveOffloadedMoEMap(rk, eb.moe_pool_layer_idx, pairs);
                        const use_moe_gemv = (m_tokens <= 4);
                        const block_m: u32 = if (use_moe_gemv) 8 else 32;
                        try self.sub(rk, mk.mxfp_moe_sort, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MxfpMoeSortArgs{
                            .eids_va = rk.eids_va,
                            .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                            .expert_ids_va = rk.moe_act_eids_va,
                            .num_tokens_post_padded_va = rk.moe_n_pad_va,
                            .size_m = m_tokens,
                            .top_k = tk,
                            .n_experts = ne,
                            .block_m = block_m,
                            .identity_routes = 0,
                            .pad0 = 0,
                        });
                        const max_act_blocks: u32 = (pairs + @min(pairs, ne) * (block_m - 1) + block_m - 1) / block_m;
                        if (!eb.moe_resident) {
                            const remap_k = rk.remap_i32_k orelse return error.MissingKernel;
                            try self.sub(rk, remap_k, .{ (max_act_blocks + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RemapI32Args{
                                .map_va = rk.moe_slot_map_s.va,
                                .vals_va = rk.moe_act_eids_va,
                                .n_elems = max_act_blocks,
                                .map_len = ne,
                            });
                        }
                        if (!eb.is_mxfp8) {
                            const k13 = if (use_moe_gemv) mk.mxfp4_moe_gemv else mk.mxfp4_moe_gemm;
                            const gx13: u32 = if (use_moe_gemv) (inter_loc + 1) / 2 else (inter_loc + 63) / 64;
                            const blk13: [3]u32 = if (use_moe_gemv) .{ 64, 1, 1 } else .{ 128, 1, 1 };
                            try self.sub(rk, k13, .{ gx13, max_act_blocks, 1 }, blk13, abi.Hix2Mxfp4MoeArgs{
                                .a_va = rk.norm_out_va,
                                .a_scale_va = 0,
                                .c_va = rk.gate_buf_va,
                                .b_q_va = eb.w1_q_va,
                                .b_scale_va = eb.w1_sc_va,
                                .topk_weights_va = 0,
                                .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                                .expert_ids_va = rk.moe_act_eids_va,
                                .num_tokens_post_padded_va = rk.moe_n_pad_va,
                                .size_m = m_tokens,
                                .size_n = inter_loc,
                                .size_k = h,
                                .top_k = tk,
                                .expert_weight_stride = eb.w1_q_stride_bytes / 4,
                                .expert_scales_stride = eb.w1_sc_stride,
                                .mul_topk_weight = 0,
                                .output_topk = 0,
                                .use_slc = 0,
                                .out_f32 = 0,
                            });
                            try self.sub(rk, k13, .{ gx13, max_act_blocks, 1 }, blk13, abi.Hix2Mxfp4MoeArgs{
                                .a_va = rk.norm_out_va,
                                .a_scale_va = 0,
                                .c_va = rk.up_buf_va,
                                .b_q_va = eb.w3_q_va,
                                .b_scale_va = eb.w3_sc_va,
                                .topk_weights_va = 0,
                                .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                                .expert_ids_va = rk.moe_act_eids_va,
                                .num_tokens_post_padded_va = rk.moe_n_pad_va,
                                .size_m = m_tokens,
                                .size_n = inter_loc,
                                .size_k = h,
                                .top_k = tk,
                                .expert_weight_stride = eb.w1_q_stride_bytes / 4,
                                .expert_scales_stride = eb.w1_sc_stride,
                                .mul_topk_weight = 0,
                                .output_topk = 0,
                                .use_slc = 0,
                                .out_f32 = 0,
                            });
                        } else {
                            const k13 = if (use_moe_gemv) mk.mxfp8_moe_gemv else mk.mxfp8_moe_gemm;
                            const gx13: u32 = if (use_moe_gemv) (inter_loc + 1) / 2 else (inter_loc + 63) / 64;
                            const blk13: [3]u32 = if (use_moe_gemv) .{ 64, 1, 1 } else .{ 128, 1, 1 };
                            try self.sub(rk, k13, .{ gx13, max_act_blocks, 1 }, blk13, abi.Hix2Mxfp8MoeArgs{
                                .a_va = rk.norm_out_va,
                                .a_scale_va = 0,
                                .c_va = rk.gate_buf_va,
                                .b_q_va = eb.w1_q_va,
                                .b_scale_va = eb.w1_sc_va,
                                .topk_weights_va = 0,
                                .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                                .expert_ids_va = rk.moe_act_eids_va,
                                .num_tokens_post_padded_va = rk.moe_n_pad_va,
                                .size_m = m_tokens,
                                .size_n = inter_loc,
                                .size_k = h,
                                .group_size = 32,
                                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                                .top_k = tk,
                                .expert_weight_stride = eb.w1_q_stride_bytes,
                                .expert_scales_stride = eb.w1_sc_stride,
                                .mul_topk_weight = 0,
                                .output_topk = 0,
                                .use_slc = 0,
                                .a_scale_k_groups = 0,
                                .out_f32 = 0,
                                .pad = 0,
                            });
                            try self.sub(rk, k13, .{ gx13, max_act_blocks, 1 }, blk13, abi.Hix2Mxfp8MoeArgs{
                                .a_va = rk.norm_out_va,
                                .a_scale_va = 0,
                                .c_va = rk.up_buf_va,
                                .b_q_va = eb.w3_q_va,
                                .b_scale_va = eb.w3_sc_va,
                                .topk_weights_va = 0,
                                .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                                .expert_ids_va = rk.moe_act_eids_va,
                                .num_tokens_post_padded_va = rk.moe_n_pad_va,
                                .size_m = m_tokens,
                                .size_n = inter_loc,
                                .size_k = h,
                                .group_size = 32,
                                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                                .top_k = tk,
                                .expert_weight_stride = eb.w1_q_stride_bytes,
                                .expert_scales_stride = eb.w1_sc_stride,
                                .mul_topk_weight = 0,
                                .output_topk = 0,
                                .use_slc = 0,
                                .a_scale_k_groups = 0,
                                .out_f32 = 0,
                                .pad = 0,
                            });
                        }
                        try self.sub(rk, rk.k.clamped_swiglu, .{ (pairs * inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                            .gate_va = rk.gate_buf_va,
                            .up_va = rk.up_buf_va,
                            .out_va = rk.gate_buf_va,
                            .n_rows = pairs,
                            .inter_dim = inter_loc,
                            .in_stride = inter_loc,
                            .out_stride = inter_loc,
                            .limit = mc.swiglu_limit,
                            .pad0 = 0,
                        });
                        if (!eb.is_mxfp8) {
                            const k2 = if (use_moe_gemv) mk.mxfp4_moe_gemv else mk.mxfp4_moe_gemm;
                            const gx2: u32 = if (use_moe_gemv) (h + 1) / 2 else (h + 63) / 64;
                            const blk2: [3]u32 = if (use_moe_gemv) .{ 64, 1, 1 } else .{ 128, 1, 1 };
                            try self.sub(rk, k2, .{ gx2, max_act_blocks, 1 }, blk2, abi.Hix2Mxfp4MoeArgs{
                                .a_va = rk.gate_buf_va,
                                .a_scale_va = 0,
                                .c_va = rk.routed_out_va,
                                .b_q_va = eb.w2_q_va,
                                .b_scale_va = eb.w2_sc_va,
                                .topk_weights_va = 0,
                                .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                                .expert_ids_va = rk.moe_act_eids_va,
                                .num_tokens_post_padded_va = rk.moe_n_pad_va,
                                .size_m = pairs,
                                .size_n = h,
                                .size_k = inter_loc,
                                .top_k = 1,
                                .expert_weight_stride = eb.w2_q_stride_bytes / 4,
                                .expert_scales_stride = eb.w2_sc_stride,
                                .mul_topk_weight = 0,
                                .output_topk = 0,
                                .use_slc = 0,
                                .out_f32 = 0,
                            });
                        } else {
                            const k2 = if (use_moe_gemv) mk.mxfp8_moe_gemv else mk.mxfp8_moe_gemm;
                            const gx2: u32 = if (use_moe_gemv) (h + 1) / 2 else (h + 63) / 64;
                            const blk2: [3]u32 = if (use_moe_gemv) .{ 64, 1, 1 } else .{ 128, 1, 1 };
                            try self.sub(rk, k2, .{ gx2, max_act_blocks, 1 }, blk2, abi.Hix2Mxfp8MoeArgs{
                                .a_va = rk.gate_buf_va,
                                .a_scale_va = 0,
                                .c_va = rk.routed_out_va,
                                .b_q_va = eb.w2_q_va,
                                .b_scale_va = eb.w2_sc_va,
                                .topk_weights_va = 0,
                                .sorted_token_ids_va = rk.moe_sorted_pairs_va,
                                .expert_ids_va = rk.moe_act_eids_va,
                                .num_tokens_post_padded_va = rk.moe_n_pad_va,
                                .size_m = pairs,
                                .size_n = h,
                                .size_k = inter_loc,
                                .group_size = 32,
                                .scale_mode = abi.HIX2_MXFP_SCALE_UE8M0_32,
                                .top_k = 1,
                                .expert_weight_stride = eb.w2_q_stride_bytes,
                                .expert_scales_stride = eb.w2_sc_stride,
                                .mul_topk_weight = 0,
                                .output_topk = 0,
                                .use_slc = 0,
                                .a_scale_k_groups = 0,
                                .out_f32 = 0,
                                .pad = 0,
                            });
                        }
                    },
                    .hi2v6 => |eb| {
                        const inter_loc = eb.w1_rows_local;
                        const mk = rk.k.metal.?;
                        const use_dsv41_moe = !eb.has_cb3;
                        const use_moe_nax = (m_tokens >= 64 and mc.hi2_blk_k == 0 and !eb.has_blk_scales and !eb.has_cb3 and (inter_loc & 15) == 0 and (h & 63) == 0);
                        const use_chunked_moe = use_moe_nax and m_tokens >= 1024 and mk.moe_make_chunks != null and mk.v6_moe_nax_bucketed_bm64_bk128_chunked != null;
                        const use_fused_m1_w13_coal = (m_tokens == 1) and self.is_metal and lay.moe_all_soa_shfl and lay.moe_all_w13_coal_ok and !eb.has_blk_scales and !eb.has_cb3 and self.m1_kernel_override != 1 and (mk.v6_moe_m1_w13_coal != null);
                        const use_fused_m1_w13 = use_fused_m1_w13_coal or ((m_tokens == 1) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (mk.v6_moe_m1_w13_swiglu != null));
                        const use_fused_m8_w13_opt = (m_tokens > 1 and m_tokens <= 8) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (mk.v6_moe_bucketed_w13_soa_h4_opt != null);
                        const use_fused_m8_w13 = use_fused_m8_w13_opt or ((m_tokens > 1 and m_tokens <= 8) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (mk.v6_moe_bucketed_w13_soa_h4 != null));
                        if (m_tokens > 1) {
                            const max_act_u = @min(pairs, ne);
                            try self.sub(rk, rk.k.moe_bucket, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
                                .eids_va = rk.eids_va,
                                .active_eids_va = rk.moe_act_eids_va,
                                .active_offs_va = rk.moe_act_offs_va,
                                .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                .pairs = pairs,
                                .n_experts = ne,
                            });
                            if (use_chunked_moe) {
                                const max_chunks: u32 = max_act_u + pairs / 64;
                                try self.sub(rk, mk.moe_make_chunks.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeBucketArgs{
                                    .eids_va = 0,
                                    .active_eids_va = rk.moe_chunks_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = 0,
                                    .pairs = max_act_u,
                                    .n_experts = max_chunks,
                                });
                                const chk_k = if (lay.moe_all_soa_shfl and mk.v6_moe_nax_bk128_shfl != null)
                                    mk.v6_moe_nax_bk128_shfl.?
                                else
                                    mk.v6_moe_nax_bucketed_bm64_bk128_chunked.?;
                                try self.sub(rk, chk_k, .{ (inter_loc + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, abi.Hix2V6MoeChunkedArgs{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .desc_va = eb.w1_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .chunks_va = rk.moe_chunks_va,
                                    .out_va = rk.gate_buf_va,
                                    .max_chunks = max_chunks,
                                    .out_stride = inter_loc,
                                    .expert_mod = ne,
                                    .x_src_div = tk,
                                    .out_f32 = 0,
                                    ._pad0 = 0,
                                });
                                try self.sub(rk, chk_k, .{ (inter_loc + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, abi.Hix2V6MoeChunkedArgs{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .desc_va = eb.w3_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .chunks_va = rk.moe_chunks_va,
                                    .out_va = rk.up_buf_va,
                                    .max_chunks = max_chunks,
                                    .out_stride = inter_loc,
                                    .expert_mod = ne,
                                    .x_src_div = tk,
                                    .out_f32 = 0,
                                    ._pad0 = 0,
                                });
                            } else if (use_fused_m8_w13) {
                                const w13_k = if (use_fused_m8_w13_opt) mk.v6_moe_bucketed_w13_soa_h4_opt.? else mk.v6_moe_bucketed_w13_soa_h4.?;
                                const w13_blk: [3]u32 = if (use_fused_m8_w13_opt) .{ 128, 1, 1 } else .{ 256, 1, 1 };
                                try self.sub(rk, w13_k, .{ (inter_loc + 15) / 16, max_act_u, 1 }, w13_blk, abi.Hix2V6MoeW13Args{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .w1_desc_va = eb.w1_descs_va,
                                    .w3_desc_va = eb.w3_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .out_va = rk.gate_buf_va,
                                    .max_active_u = max_act_u,
                                    .out_stride = inter_loc,
                                    .expert_mod = ne,
                                    .x_src_div = tk,
                                    .out_f32 = 0,
                                    .grid_z = 1,
                                    .swiglu_limit = mc.swiglu_limit,
                                    ._pad0 = 0,
                                });
                            } else {
                                const use_bk128 = use_moe_nax and m_tokens >= 3072 and mk.v6_moe_nax_bucketed_bm64_bk128 != null;
                                const moe_k13 = if (use_bk128)
                                    mk.v6_moe_nax_bucketed_bm64_bk128.?
                                else if (use_moe_nax)
                                    (if (m_tokens >= 3072) mk.v6_moe_nax_bucketed_bm64 else mk.v6_moe_nax_bucketed)
                                else
                                    (if (use_dsv41_moe) mk.v6_gemv_a8_dsv41_bucketed_lds_u4 else mk.v6_gemv_a8_bucketed);
                                const grid_x13: u32 = if (use_moe_nax) (inter_loc + 63) / 64 else (inter_loc + 15) / 16;
                                const blk13: [3]u32 = if (use_bk128) .{ 256, 1, 1 } else if (use_moe_nax or use_dsv41_moe) .{ 128, 1, 1 } else .{ 256, 1, 1 };
                                try self.sub(rk, moe_k13, .{ grid_x13, max_act_u, 1 }, blk13, abi.Hix2V6BucketGemvArgs{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .desc_va = eb.w1_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .out_va = rk.gate_buf_va,
                                    .max_active_u = max_act_u,
                                    .out_stride = inter_loc,
                                    .expert_mod = ne,
                                    .x_src_div = tk,
                                    .out_f32 = 0,
                                    ._pad0 = 0,
                                });
                                try self.sub(rk, moe_k13, .{ grid_x13, max_act_u, 1 }, blk13, abi.Hix2V6BucketGemvArgs{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .desc_va = eb.w3_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .out_va = rk.up_buf_va,
                                    .max_active_u = max_act_u,
                                    .out_stride = inter_loc,
                                    .expert_mod = ne,
                                    .x_src_div = tk,
                                    .out_f32 = 0,
                                    ._pad0 = 0,
                                });
                            }
                        } else if (use_fused_m1_w13) {
                            const m1_w13_k = if (use_fused_m1_w13_coal) mk.v6_moe_m1_w13_coal.? else mk.v6_moe_m1_w13_swiglu.?;
                            try self.sub(rk, m1_w13_k, .{ (inter_loc + 15) / 16, pairs, 1 }, .{ 256, 1, 1 }, abi.Hix2V6MoeM1W13Args{
                                .x_i8_va = rk.x_i8_va,
                                .x_sc_va = rk.x_sc_va,
                                .w1_desc_va = eb.w1_descs_va,
                                .w3_desc_va = eb.w3_descs_va,
                                .router_ids_va = rk.eids_va,
                                .out_va = rk.gate_buf_va,
                                .m_tokens = pairs,
                                .out_stride = inter_loc,
                                .expert_mod = ne,
                                .x_src_div = tk,
                                .out_f32 = 0,
                                .limit = mc.swiglu_limit,
                            });
                        } else {
                            const moe_sel13 = self.selectM1Kernel(rk, use_dsv41_moe);
                            try self.sub(rk, moe_sel13.kd, .{ (inter_loc + moe_sel13.row_div - 1) / moe_sel13.row_div, pairs, 1 }, moe_sel13.blk, abi.Hix2V5GemvA8Args{
                                .x_i8_va = rk.x_i8_va,
                                .x_sc_va = rk.x_sc_va,
                                .desc_va = eb.w1_descs_va,
                                .router_ids_va = rk.eids_va,
                                .out_va = rk.gate_buf_va,
                                .m_tokens = pairs,
                                .out_stride = inter_loc,
                                .expert_mod = ne,
                                .x_src_div = tk,
                                .out_f32 = 0,
                                .use_slc = 0,
                            });
                            try self.sub(rk, moe_sel13.kd, .{ (inter_loc + moe_sel13.row_div - 1) / moe_sel13.row_div, pairs, 1 }, moe_sel13.blk, abi.Hix2V5GemvA8Args{
                                .x_i8_va = rk.x_i8_va,
                                .x_sc_va = rk.x_sc_va,
                                .desc_va = eb.w3_descs_va,
                                .router_ids_va = rk.eids_va,
                                .out_va = rk.up_buf_va,
                                .m_tokens = pairs,
                                .out_stride = inter_loc,
                                .expert_mod = ne,
                                .x_src_div = tk,
                                .out_f32 = 0,
                                .use_slc = 0,
                            });
                        }
                        if (!use_fused_m1_w13 and !use_fused_m8_w13) {
                            try self.sub(rk, rk.k.clamped_swiglu, .{ (pairs * inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
                                .gate_va = rk.gate_buf_va,
                                .up_va = rk.up_buf_va,
                                .out_va = rk.gate_buf_va,
                                .n_rows = pairs,
                                .inter_dim = inter_loc,
                                .in_stride = inter_loc,
                                .out_stride = inter_loc,
                                .limit = mc.swiglu_limit,
                                .pad0 = 0,
                            });
                        }
                        try self.quantizeAct(rk, rk.gate_buf_va, pairs, inter_loc, rk.x_i8_va, rk.x_sc_va);
                        if (m_tokens > 1) {
                            const max_act_u = @min(pairs, ne);
                            if (use_chunked_moe) {
                                const max_chunks: u32 = max_act_u + pairs / 64;
                                const chk_k2 = if (lay.moe_all_soa_shfl and mk.v6_moe_nax_bk128_shfl != null)
                                    mk.v6_moe_nax_bk128_shfl.?
                                else
                                    mk.v6_moe_nax_bucketed_bm64_bk128_chunked.?;
                                try self.sub(rk, chk_k2, .{ (h + 63) / 64, max_chunks, 1 }, .{ 256, 1, 1 }, abi.Hix2V6MoeChunkedArgs{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .desc_va = eb.w2_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .chunks_va = rk.moe_chunks_va,
                                    .out_va = rk.routed_out_va,
                                    .max_chunks = max_chunks,
                                    .out_stride = h,
                                    .expert_mod = ne,
                                    .x_src_div = 1,
                                    .out_f32 = 0,
                                    ._pad0 = 0,
                                });
                            } else {
                                const use_bkt_soa_w4 = !use_moe_nax and (m_tokens <= 8) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (mk.v6_moe_bucketed_soa_h4_w4 != null);
                                const use_bkt_soa_w2 = use_bkt_soa_w4 or (!use_moe_nax and (m_tokens <= 8) and lay.moe_all_soa_shfl and self.m1_kernel_override != 1 and (mk.v6_moe_bucketed_soa_h4 != null));
                                const use_bk128_2 = use_moe_nax and m_tokens >= 3072 and mk.v6_moe_nax_bucketed_bm64_bk128 != null;
                                const moe_k2 = if (use_bk128_2)
                                    mk.v6_moe_nax_bucketed_bm64_bk128.?
                                else if (use_moe_nax)
                                    (if (m_tokens >= 3072) mk.v6_moe_nax_bucketed_bm64 else mk.v6_moe_nax_bucketed)
                                else if (use_bkt_soa_w4)
                                    mk.v6_moe_bucketed_soa_h4_w4.?
                                else if (use_bkt_soa_w2)
                                    mk.v6_moe_bucketed_soa_h4.?
                                else
                                    (if (use_dsv41_moe) mk.v6_gemv_a8_dsv41_bucketed_lds_u4 else mk.v6_gemv_a8_bucketed);
                                const grid_x2: u32 = if (use_moe_nax) (h + 63) / 64 else (h + 15) / 16;
                                const blk2: [3]u32 = if (use_bkt_soa_w4) .{ 128, 1, 1 } else if (use_bk128_2 or use_bkt_soa_w2) .{ 256, 1, 1 } else if (use_moe_nax or use_dsv41_moe) .{ 128, 1, 1 } else .{ 256, 1, 1 };
                                try self.sub(rk, moe_k2, .{ grid_x2, max_act_u, 1 }, blk2, abi.Hix2V6BucketGemvArgs{
                                    .x_i8_va = rk.x_i8_va,
                                    .x_sc_va = rk.x_sc_va,
                                    .desc_va = eb.w2_descs_va,
                                    .active_eids_va = rk.moe_act_eids_va,
                                    .active_offs_va = rk.moe_act_offs_va,
                                    .sorted_pairs_va = rk.moe_sorted_pairs_va,
                                    .out_va = rk.routed_out_va,
                                    .max_active_u = max_act_u,
                                    .out_stride = h,
                                    .expert_mod = ne,
                                    .x_src_div = 1,
                                    .out_f32 = 0,
                                    ._pad0 = 0,
                                });
                            }
                        } else {
                            const use_m1_soa_coal2 = self.is_metal and lay.moe_all_soa_shfl and !eb.has_blk_scales and !eb.has_cb3 and self.m1_kernel_override != 1 and (mk.v6_gemv_a8_dsv41_soa_coal != null);
                            const moe_sel2: M1KernelSel = if (use_m1_soa_coal2)
                                .{ .kd = mk.v6_gemv_a8_dsv41_soa_coal.?, .blk = .{ 256, 1, 1 } }
                            else
                                self.selectM1Kernel(rk, use_dsv41_moe);
                            try self.sub(rk, moe_sel2.kd, .{ (h + moe_sel2.row_div - 1) / moe_sel2.row_div, pairs, 1 }, moe_sel2.blk, abi.Hix2V5GemvA8Args{
                                .x_i8_va = rk.x_i8_va,
                                .x_sc_va = rk.x_sc_va,
                                .desc_va = eb.w2_descs_va,
                                .router_ids_va = rk.eids_va,
                                .out_va = rk.routed_out_va,
                                .m_tokens = pairs,
                                .out_stride = h,
                                .expert_mod = ne,
                                .x_src_div = 1,
                                .out_f32 = 0,
                                .use_slc = 0,
                            });
                        }
                    },
                }
                if (do_prof) try profTick.tick(self, &p_acc, 9, &t_ph, use_gpu_ts, all_ranks, &ts_len);
            } else if (!need_wave_host) {
                const use_fitq2_cpu_tail = (!fitq2_stage and span_mode == .full and !self.is_metal and
                    self.fitq2_cpu_tail != null and !self.fitq2_cpu_tail.?.auto_disabled and
                    self.ranks.len >= 1 and self.ranks.len <= Fitq2CpuTailState.MAX_RANKS and
                    self.ranks.len <= self.fitq2_cpu_tail.?.max_ranks and
                    lay0.experts == .fitq2 and m_tokens >= 1 and m_tokens <= 8 and pairs <= 48 and
                    (h % cold_expert_v7.FITQ2_A8_BLOCK_SIZE) == 0 and
                    (self.ranks[0].w.tp_plan.moe_inter_local % cold_expert_v7.FITQ2_A8_BLOCK_SIZE) == 0);
                if (use_fitq2_cpu_tail) {
                    try self.executeFitq2HybridCpuTailLayer(li, m_tokens, tk, h, mc.swiglu_limit, ne, pairs);
                } else {
                    for (self.ranks, 0..) |*rk, ri| {
                        const lay = &rk.w.layers[li];
                        const n_exp_arg: u32 = switch (lay.experts) {
                            .hi2v6 => |eb| eb.n_experts_local,
                            .mxfp => |eb| eb.n_experts_local,
                            .trellismx => |eb| eb.n_experts_local,
                            .fitq2 => |bank| bank.n_experts_local,
                        };
                        const is_ep: bool = switch (lay.experts) {
                            .hi2v6 => |eb| eb.is_ep,
                            .mxfp => |eb| eb.is_ep,
                            .trellismx => |eb| eb.is_ep,
                            .fitq2 => |bank| bank.ep_world > 1,
                        };
                        var rids_va = if (is_ep) rk.wave_eids_va else rk.eids_va;
                        if (staged_banks[ri] != null) {
                            if (!staged_banks[ri].?.deferred_gate)
                                try rk.fitq2_stage_overlap.?.dependGate(self.device, rk.q, li, staged_banks[ri].?.gate_ready);
                            rids_va = cold_routes[ri] orelse rids_va;
                        } else if (is_ep) {
                            const ep_r: u32 = switch (lay.experts) {
                                .hi2v6 => |eb| eb.ep_rank,
                                .mxfp => |eb| eb.ep_rank,
                                .trellismx => |eb| eb.ep_rank,
                                .fitq2 => |bank| bank.ep_rank,
                            };
                            const ep_w: u32 = switch (lay.experts) {
                                .hi2v6 => |eb| eb.ep_world,
                                .mxfp => |eb| eb.ep_world,
                                .trellismx => |eb| eb.ep_world,
                                .fitq2 => |bank| bank.ep_world,
                            };
                            rids_va = try self.filterExpertParallelRoutes(rk, pairs, ne, ep_r, ep_w);
                        }
                        if (mark_waits) try self.device.submitBarrierEx(rk.q, &.{}, PrefillCopies.waitMark(self, ri, li, false), .{ .flush_doorbell = false });
                        if (manage_cold_stage and fitq2_stage and (tail_step == null or tail_step.?.lane == 0)) try rk.w.fitq2_pager.?.waitPrefillColdStage(li, rk.q);
                        if (mark_waits) try self.device.submitBarrierEx(rk.q, &.{}, PrefillCopies.waitMark(self, ri, li, true), .{ .flush_doorbell = false });
                        try self.submitRdnaRoutedMoeDispatch(rk, lay, m_tokens, tk, rk.w.tp_plan.moe_inter_local, h, mc.swiglu_limit, rids_va, n_exp_arg, pairs, fitq2_stage, staged_banks[ri]);
                        if (manage_cold_stage and fitq2_stage and (tail_step == null or tail_step.?.last)) try rk.w.fitq2_pager.?.releasePrefillColdStage(li, rk.q);
                    }
                }
                if (do_prof) {
                    const lay0_moe = &self.ranks[0].w.layers[li];
                    const fitq2_pcie_direct = (!fitq2_stage and lay0_moe.experts == .fitq2 and (lay0_moe.experts.fitq2.host_experts != 0 or lay0_moe.experts.fitq2.cold_pages_va != 0));
                    try profTick.tick(self, &p_acc, if (fitq2_pcie_direct) 10 else 9, &t_ph, use_gpu_ts, all_ranks, &ts_len);
                }
            } else {
                // Offloaded or EP wave-partitioned dispatch across ranks.
                try self.syncAll();
                try self.ranks[0].scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(self.host_rids[0..pairs]), self.ranks[0].eids_s);
                try self.ranks[0].scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(self.host_wts[0..pairs]), self.ranks[0].eweights_s);
                if (do_prof) try profTick.tick(self, &p_acc, 8, &t_ph, use_gpu_ts, all_ranks, &ts_len);

                if (self.ranks.len <= 1) {
                    try self.runRankMoEOffloadWaves(&self.ranks[0], li, m_tokens, tk, h, mc.swiglu_limit, ne, pairs);
                } else {
                    var worker_errs: [abi.HIX2_TP_MAX_WORLD]?anyerror = @splat(null);
                    var threads: [abi.HIX2_TP_MAX_WORLD]?std.Thread = @splat(null);
                    errdefer {
                        for (1..self.ranks.len) |rj| {
                            if (threads[rj]) |th| {
                                th.join();
                                threads[rj] = null;
                            }
                        }
                    }
                    for (1..self.ranks.len) |ri| {
                        threads[ri] = try std.Thread.spawn(.{}, runRankMoEOffloadWorker, .{
                            self,
                            &self.ranks[ri],
                            li,
                            m_tokens,
                            tk,
                            h,
                            mc.swiglu_limit,
                            ne,
                            pairs,
                            &worker_errs[ri],
                        });
                    }
                    const r0_res = self.runRankMoEOffloadWaves(&self.ranks[0], li, m_tokens, tk, h, mc.swiglu_limit, ne, pairs);
                    for (1..self.ranks.len) |ri| {
                        if (threads[ri]) |th| {
                            th.join();
                            threads[ri] = null;
                        }
                    }
                    try r0_res;
                    for (1..self.ranks.len) |ri| {
                        if (worker_errs[ri]) |e| return e;
                    }
                }
                if (do_prof) try profTick.tick(self, &p_acc, 10, &t_ph, use_gpu_ts, all_ranks, &ts_len);
            }

            const steer_ffn_active = steer_ctx.wantsFfnHook(&self.steer, &self.act_prog, li);
            const steer_post_active = steer_ctx.wantsPostLayerHook(&self.steer, &self.act_prog, li);
            if (!steer_ffn_active and self.ranks.len == 1 and lay0.experts != .trellismx and self.ranks[0].k.metal != null and self.ranks[0].k.metal.?.moe_accum_mhc_combine != null) {
                const rk = &self.ranks[0];
                try self.sub(rk, rk.k.metal.?.moe_accum_mhc_combine.?, .{ m_tokens, (h + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeAccumMhcArgs{
                    .routed_va = rk.routed_out_va,
                    .shared_va = rk.shared_out_va,
                    .weights_va = rk.eweights_va,
                    .res_va = rk.res_va,
                    .gates_va = cur_prev_gates_vas[0],
                    .m_tokens = m_tokens,
                    .hidden = h,
                    .top_k = tk,
                    .has_shared = @intFromBool(rk.w.tp_plan.shared_active),
                    .res_is_f32 = res_f32,
                    .pad0 = 0,
                });
                if (do_prof) try profTick.tick(self, &p_acc, 11, &t_ph, use_gpu_ts, all_ranks, &ts_len);
            } else {
                const lay0_is_ep: bool = switch (lay0.experts) {
                    .hi2v6 => |eb| eb.is_ep,
                    .mxfp => |eb| eb.is_ep,
                    .trellismx => |eb| eb.is_ep,
                    .fitq2 => |bank| bank.ep_world > 1,
                };
                const accum_use_wave_wts = (!self.is_metal and !need_wave_host and lay0_is_ep);
                var prestaged_ar2 = false;
                switch (lay0.experts) {
                    .trellismx => {
                        for (self.ranks) |*rk| {
                            const tb = rk.w.layers[li].experts.trellismx;
                            try self.sub(rk, rk.k.trellis_output_accum.?, .{ m_tokens, (h + 511) / 512, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41TrellisOutputArgs{
                                .routed_va = rk.routed_out_va,
                                .shared_va = rk.shared_out_va,
                                .weights_va = if (accum_use_wave_wts) rk.wave_eweights_va else rk.eweights_va,
                                .down_svh_va = tb.down_svh_va,
                                .out_va = rk.delta_va,
                                .m_tokens = m_tokens,
                                .hidden = h,
                                .top_k = tk,
                                .has_shared = @intFromBool(rk.w.tp_plan.shared_active),
                            });
                        }
                    },
                    else => {
                        var can_prestage_l1 = (!steer_ffn_active and !self.is_metal and self.ranks.len > 1 and m_tokens >= 64 and
                            (h & 7) == 0 and tk <= 16 and self.tp_group != null and
                            self.tp_group.?.canPrestageHierMhcL1(@as(usize, m_tokens) * h));
                        if (can_prestage_l1) {
                            for (self.ranks) |*rk| {
                                if (rk.k.moe_accum_vec8_p2p_stage == null or ((rk.routed_out_va | rk.shared_out_va) & 15) != 0) {
                                    can_prestage_l1 = false;
                                    break;
                                }
                            }
                        }
                        if (can_prestage_l1) {
                            const tp = &self.tp_group.?;
                            const topo_pad = tp.hierTopoPadForPrestage();
                            for (self.ranks, 0..) |*rk, ri| {
                                try self.sub(rk, rk.k.moe_accum_vec8_p2p_stage.?, .{ m_tokens, (h + 2047) / 2048, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeAccumP2pArgs{
                                    .routed_va = rk.routed_out_va,
                                    .shared_va = rk.shared_out_va,
                                    .weights_va = if (accum_use_wave_wts) rk.wave_eweights_va else rk.eweights_va,
                                    .p2p_state_va = tp.state_vas[ri],
                                    .m_tokens = m_tokens,
                                    .hidden = h,
                                    .top_k = tk,
                                    .has_shared = @intFromBool(rk.w.tp_plan.shared_active),
                                    .topo_pad = topo_pad,
                                    .pad0 = 0,
                                    .pad1 = 0,
                                });
                            }
                            prestaged_ar2 = true;
                        } else {
                            for (self.ranks) |*rk| {
                                const use_accum_vec8 = ((h & 7) == 0 and tk <= 16 and rk.k.moe_accum_vec8 != null and ((rk.routed_out_va | rk.shared_out_va | rk.delta_va) & 15) == 0);
                                const accum_k = if (use_accum_vec8) rk.k.moe_accum_vec8.? else rk.k.moe_accum;
                                const accum_gy: u32 = if (use_accum_vec8) (h + 2047) / 2048 else (h + 255) / 256;
                                try self.sub(rk, accum_k, .{ m_tokens, accum_gy, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MoeAccumArgs{
                                    .routed_va = rk.routed_out_va,
                                    .shared_va = rk.shared_out_va,
                                    .weights_va = if (accum_use_wave_wts) rk.wave_eweights_va else rk.eweights_va,
                                    .out_va = rk.delta_va,
                                    .m_tokens = m_tokens,
                                    .hidden = h,
                                    .top_k = tk,
                                    .has_shared = @intFromBool(rk.w.tp_plan.shared_active),
                                });
                            }
                        }
                    },
                }

                if (do_prof) try profTick.tick(self, &p_acc, 11, &t_ph, use_gpu_ts, all_ranks, &ts_len);
                var ffn_ar_mhc_fused = false;
                if (self.ranks.len > 1) {
                    if (prestaged_ar2) {
                        var res_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
                        for (0..self.ranks.len) |ri| res_vas[ri] = self.ranks[ri].res_va;
                        try self.tp_group.?.allReduceMhcCombinePrestagedL1F16Async(
                            res_vas[0..self.ranks.len],
                            cur_prev_gates_vas[0..self.ranks.len],
                            m_tokens,
                            h,
                            res_f32 != 0,
                            self.tp_queues[0..self.ranks.len],
                        );
                        ffn_ar_mhc_fused = true;
                    } else {
                        if (!steer_ffn_active) {
                            ffn_ar_mhc_fused = try self.tryAllReduceMhcCombineF16(cur_prev_gates_vas[0..self.ranks.len], m_tokens, h, res_f32);
                        }
                        if (!ffn_ar_mhc_fused) {
                            try self.allReduceF16(getDeltaVa, @as(usize, m_tokens) * h);
                        }
                    }
                }
                if (steer_ffn_active) {
                    try self.submitSteerSite(parity_graph, cur_seg, steer_ctx, .ffn_sub_out, li, m_tokens);
                }
                if (do_prof) try profTick.tick(self, &p_acc, 12, &t_ph, use_gpu_ts, all_ranks, &ts_len);

                if (!ffn_ar_mhc_fused) {
                    var can_fuse_next = (li + 1 < layer_count) and tail_step == null and !taper and
                        !steer_post_active and !capture_dspark_taps and self.d7_native == null and
                        parity_graph == null and self.ranks[0].w.layers[li + 1].engram == null and
                        self.ranks[0].w.quant_mode == .fitq2 and
                        shouldShardMhcGates(
                            self.is_metal,
                            self.ranks.len,
                            self.tp_group != null,
                            false,
                            m_tokens,
                            self.ranks[0].mhc_gates_shard_va != 0,
                        );
                    if (can_fuse_next) {
                        for (self.ranks, 0..) |*rk, ri| {
                            const nlay = &rk.w.layers[li + 1];
                            if (!self.canUseMhcCombineCollapse(rk, cur_prev_gates_vas[ri], nlay.attn_norm_va, h, res_f32)) {
                                can_fuse_next = false;
                                break;
                            }
                        }
                    }
                    if (can_fuse_next) {
                        for (self.ranks, 0..) |*rk, ri| {
                            const nlay = &rk.w.layers[li + 1];
                            try self.submitMhcCombineCollapseChunked(
                                rk,
                                cur_prev_gates_vas[ri],
                                nlay.attn_norm_va,
                                nlay.attn_norm_is_bf16,
                                m_tokens,
                                hc,
                                h,
                                eps,
                                res_f32,
                            );
                        }
                        prev_attn_norm_fused = true;
                    } else {
                        const mhc_gy = if (self.is_metal) (h + 255) / 256 else (h + 511) / 512;
                        for (self.ranks, 0..) |*rk, ri| {
                            try self.sub(rk, rk.k.mhc_combine, .{ m_tokens, mhc_gy, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
                                .res_va = rk.res_va,
                                .delta_va = rk.delta_va,
                                .gates_va = cur_prev_gates_vas[ri],
                                .m_tokens = m_tokens,
                                .hidden = h,
                                .res_is_f32 = res_f32,
                                .pad0 = 0,
                            });
                        }
                    }
                }
            }
            if (steer_post_active) {
                try self.submitSteerSite(parity_graph, cur_seg, steer_ctx, .post_layer, li, m_tokens);
            }
            if ((self.d7_prompt != 0 or batch_slots_opt != null) and self.d7_native != null and li == 39) {
                const src = &self.ranks[0];
                try self.d7RowsBatch(batch_slots_opt, "post", li, start_pos, m_tokens, 81920, src.scratch_arena.buf, src.res_va);
                try self.d7RowsBatch(batch_slots_opt, "gates", li, start_pos, m_tokens, 96, src.scratch_arena.buf, cur_prev_gates_vas[0]);
            }
            if (capture_resid) {
                if (self.resid_capture) |*rc| {
                    const rk0_c = &self.ranks[0];
                    const row_bytes: usize = @as(usize, hc) * h * @sizeOf(f32);
                    const src_va = rk0_c.res_va + @as(u64, m_tokens - 1) * row_bytes;
                    const dst_va = rc.dev_buf.va + @as(u64, li) * row_bytes;
                    try self.device.submitCopyAsync(rk0_c.q, dst_va, src_va, row_bytes, null);
                }
            }
            has_prev = true;
        }

        // YOCO chunks omit the output head. They still need to harvest
        // their phase markers before the next chunk reuses the signals.
        if (prefix_layers == null and (tail_step == null or layer_count == mc.num_hidden_layers)) {
            // Collapse 4 streams (last token or all verify tokens) + final norm + LM head + greedy argmax
            if (!run_head) return;
            const rk0 = &self.ranks[0];
            const n_out: u32 = if (want_all_logits) m_tokens else 1;
            const head_tp = (self.ranks.len > 1 and rk0.w.tp_plan.head_sharded and rk0.k.argmax_pair_f32 != null and self.tp_group != null);
            const lm_batched = (n_out > 1 and n_out <= 8) or
                wideHead(self.fitq2_head24, self.ranks.len, head_tp, self.fitq2_joint16 and batch_slots_opt != null, n_out) or
                (self.fitq2_solo9 and head_tp and n_out == 9);
            if (head_tp) {
                var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
                var id_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
                var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
                for (self.ranks, 0..) |*rk, ri| {
                    const out_res_va = if (want_all_logits) rk.res_va else rk.res_va + @as(u64, m_tokens - 1) * hc * h * res_elem_bytes;
                    const out_pg_va = if (want_all_logits) cur_prev_gates_vas[ri] else cur_prev_gates_vas[ri] + @as(u64, m_tokens - 1) * 24 * 4;
                    try self.sub(rk, rk.k.mhc_collapse, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCollapseArgs{
                        .res_va = out_res_va,
                        .prev_gates_va = out_pg_va,
                        .norm_w_va = rk.w.norm_va,
                        .out_va = rk.hidden_last_va,
                        .m_tokens = n_out,
                        .hidden = h,
                        .has_prev = @intFromBool(has_prev),
                        .w_is_bf16 = @intFromBool(rk.w.norm_is_bf16),
                        .rms_eps = eps,
                        .res_is_f32 = res_f32,
                    });
                    const v_loc = rk.w.tp_plan.head_vocab_local;
                    try self.sub(rk, rk.k.dense_bf16_gemv, .{ (v_loc + 3) / 4, if (lm_batched) 1 else n_out, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Bf16GemvArgs{
                        .x_va = rk.hidden_last_va,
                        .w_va = rk.w.head_va,
                        .out_va = rk.logits_s.va,
                        .m_tokens = n_out,
                        .n_rows = v_loc,
                        .k_cols = h,
                        .w_is_bf16 = @intFromBool(rk.w.head_is_bf16),
                        .out_f32 = 1,
                        .pad0 = if (lm_batched) 1 else 0,
                    });
                    try self.sub(rk, rk.k.argmax_pair_f32.?, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxPairArgs{
                        .logits_va = rk.logits_s.va,
                        .out_vals_va = rk.argmax_val_s.va,
                        .out_ids_va = rk.next_tok_s.va,
                        .m_tokens = n_out,
                        .vocab = v_loc,
                    });
                    val_vas[ri] = rk.argmax_val_s.va;
                    id_vas[ri] = rk.next_tok_s.va;
                    vocab_offs[ri] = rk.w.tp_plan.head_vocab_offset;
                }
                const w = self.ranks.len;
                try self.tp_group.?.argmaxF32Async(val_vas[0..w], id_vas[0..w], id_vas[0..w], vocab_offs[0..w], n_out, self.tp_queues[0..w], null);
            } else {
                const out_res_va = if (want_all_logits) rk0.res_va else rk0.res_va + @as(u64, m_tokens - 1) * hc * h * res_elem_bytes;
                const out_pg_va = if (want_all_logits) cur_prev_gates_vas[0] else cur_prev_gates_vas[0] + @as(u64, m_tokens - 1) * 24 * 4;
                try self.sub(rk0, rk0.k.mhc_collapse, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCollapseArgs{
                    .res_va = out_res_va,
                    .prev_gates_va = out_pg_va,
                    .norm_w_va = rk0.w.norm_va,
                    .out_va = rk0.hidden_last_va,
                    .m_tokens = n_out,
                    .hidden = h,
                    .has_prev = @intFromBool(has_prev),
                    .w_is_bf16 = @intFromBool(rk0.w.norm_is_bf16),
                    .rms_eps = eps,
                    .res_is_f32 = res_f32,
                });
                try self.sub(rk0, rk0.k.dense_bf16_gemv, .{ (mc.vocab_size + 3) / 4, if (lm_batched) 1 else n_out, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41Bf16GemvArgs{
                    .x_va = rk0.hidden_last_va,
                    .w_va = rk0.w.head_va,
                    .out_va = rk0.logits_s.va,
                    .m_tokens = n_out,
                    .n_rows = mc.vocab_size,
                    .k_cols = h,
                    .w_is_bf16 = @intFromBool(rk0.w.head_is_bf16),
                    .out_f32 = 1,
                    .pad0 = if (lm_batched) 1 else 0,
                });
                try self.sub(rk0, rk0.k.argmax_f32, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ArgmaxArgs{
                    .logits_va = rk0.logits_s.va,
                    .out_ids_va = rk0.next_tok_s.va,
                    .m_tokens = n_out,
                    .vocab = mc.vocab_size,
                });
            }
            if (parity_graph) |pg| {
                const dg0 = &pg.ranks[0];
                if (cur_seg >= 1) {
                    const s0 = seg_splits[0];
                    const s1 = if (cur_seg >= 2) seg_splits[1] else dg0.patches.items.len;
                    for (dg0.patches.items[s0..s1]) |*p| p.seg_idx = 1;
                    if (cur_seg >= 2) {
                        for (dg0.patches.items[s1..]) |*p| p.seg_idx = 2;
                    }
                }
                for (0..self.ranks.len) |ri| {
                    pg.ranks[ri].seg_count = if (ri == 0) cur_seg + 1 else 1;
                }
            }
        }
        if (self.fitq_trace) |t| {
            try self.syncAll();
            t.harvest(self.device, self.ranks, "verify", m_tokens);
        }
        if (do_prof) {
            try profTick.tick(self, &p_acc, 13, &t_ph, use_gpu_ts, all_ranks, &ts_len);
            if (use_gpu_ts and ts_len > 1) {
                if (all_ranks) {
                    for (self.ranks) |*rk| self.device.flushQueue(rk.q);
                }
                if (pending) |n| {
                    if (!n.started and (self.pf_options.overlap or self.pf_options.early))
                        try n.launch(self, kv, engram_buf_idx, layer_count);
                }
                try self.device.waitSignal(self.ranks[0].q, &self.prof_ts_sigs[ts_len - 1], 60_000_000_000);
                harvestGpuPhaseSignals(self.device, self.prof_ts_sigs[0..ts_len], self.prof_ts_buckets[0..ts_len], self.prof_sys_freq, &p_acc);
                if (all_ranks) {
                    var all_rank_ms: [abi.HIX2_TP_MAX_WORLD][PROF_BUCKET_COUNT]f64 = @splat(@splat(0.0));
                    all_rank_ms[0] = p_acc;
                    std.debug.print("[DSV41-PROF-RANK r=0 m={d} pos={d}] engram_gpu={d:.2}ms qkv={d:.2}ms comp_idx={d:.2}ms mla={d:.2}ms wo={d:.2}ms ar1={d:.2}ms ffn_sh={d:.2}ms moe={d:.2}ms ar2={d:.2}ms lm={d:.2}ms\n", .{
                        m_tokens, start_pos, p_acc[0], p_acc[1], p_acc[2], p_acc[3], p_acc[4], p_acc[5], p_acc[6] + p_acc[7], p_acc[8] + p_acc[9] + p_acc[10] + p_acc[11], p_acc[12], p_acc[13],
                    });
                    for (self.ranks[1..], 0..) |*rk, i| {
                        const sigs = self.prof_other_rank_sigs[i * self.prof_ts_sigs.len ..][0..ts_len];
                        try self.device.waitSignal(rk.q, &sigs[ts_len - 1], 60_000_000_000);
                        var rank_ms: [PROF_BUCKET_COUNT]f64 = @splat(0.0);
                        harvestGpuPhaseSignals(self.device, sigs, self.prof_ts_buckets[0..ts_len], self.prof_sys_freq, &rank_ms);
                        all_rank_ms[i + 1] = rank_ms;
                        std.debug.print("[DSV41-PROF-RANK r={d} m={d} pos={d}] engram_gpu={d:.2}ms qkv={d:.2}ms comp_idx={d:.2}ms mla={d:.2}ms wo={d:.2}ms ar1={d:.2}ms ffn_sh={d:.2}ms moe={d:.2}ms ar2={d:.2}ms lm={d:.2}ms\n", .{
                            i + 1, m_tokens, start_pos, rank_ms[0], rank_ms[1], rank_ms[2], rank_ms[3], rank_ms[4], rank_ms[5], rank_ms[6] + rank_ms[7], rank_ms[8] + rank_ms[9] + rank_ms[10] + rank_ms[11], rank_ms[12], rank_ms[13],
                        });
                    }
                    if (self.ranks.len > 1) {
                        const skew = computeRankSkewSummary(all_rank_ms[0..self.ranks.len]);
                        std.debug.print("[DSV41-PROF-RANK-SUMMARY m={d} pos={d}] slowest_work_r={d} ({d:.2}ms skew={d:.2}ms) slowest_moe_r={d} ({d:.2}ms) max_ar2_r={d} ({d:.2}ms spread={d:.2}ms)\n", .{
                            m_tokens, start_pos, skew.slowest_work_rank, skew.slowest_work_ms, skew.work_skew_ms, skew.slowest_moe_rank, skew.slowest_moe_ms, skew.max_ar2_rank, skew.max_ar2_ms, skew.ar2_spread_ms,
                        });
                    }
                }
                if (decode_profile and all_ranks and self.fitq2_stage_min_uses != 0) {
                    for (self.ranks, 0..) |*rk, ri| {
                        if (rk.fitq2_stage_overlap) |overlap| {
                            const sigs = if (ri == 0) self.prof_ts_sigs[0..ts_len] else self.prof_other_rank_sigs[(ri - 1) * self.prof_ts_sigs.len ..][0..ts_len];
                            try overlap.report(self.device, ri, m_tokens, start_pos, self.fitq2_stage_min_uses, sigs, self.prof_ts_buckets[0..ts_len]);
                        }
                    }
                }
            }
            if (all_ranks_prefill and self.fitq2_pf_detail and use_gpu_ts) {
                for (0..self.ranks.len) |ri| {
                    const sigs = if (ri == 0) self.prof_ts_sigs[0..ts_len] else self.prof_other_rank_sigs[(ri - 1) * self.prof_ts_sigs.len ..][0..ts_len];
                    if (capture_copies) staged_profile.emit(self, ri, initial_pos, layer_count);
                    var ticks: [416]u64 = undefined;
                    if (ts_len > ticks.len or self.prof_sys_freq == 0) return error.InvalidTraceConfig;
                    for (sigs, 0..) |*sig, ii| {
                        const ts = self.device.readSignalTs(sig);
                        ticks[ii] = if (ts.end_ts != 0) ts.end_ts else ts.start_ts;
                    }
                    std.debug.print("[fitq2-pf-rank] rank={d} pos={d} rows={d} layers={d} hz={d} buckets={any} ticks={any}\n", .{ ri, initial_pos, total_rows, layer_count, self.prof_sys_freq, self.prof_ts_buckets[0..ts_len], ticks[0..ts_len] });
                }
            }
            var sum_ms: f64 = 0.0;
            for (p_acc) |v| sum_ms += v;
            const tag = if (self.prof_prefill and m_tokens >= 16) "DSV41-PF-PROF" else "DSV41-PROF";
            const pager_stats_after: ?expert_pager.MoeOffloadStats = blk_pa: {
                if (self.ranks[0].w.fitq2_pager) |p| break :blk_pa p.snapshotStats();
                if (self.ranks[0].w.expert_pager) |p| break :blk_pa p.stats;
                break :blk_pa null;
            };
            const n_lay_f: f64 = @floatFromInt(@max(@as(usize, 1), self.ranks[0].w.layers.len));
            if (pager_stats_before != null and pager_stats_after != null) {
                const b = pager_stats_before.?;
                const a = pager_stats_after.?;
                const d_hits = (a.hits_vram -| b.hits_vram) + (a.dual_stage_resident -| b.dual_stage_resident);
                const d_cold = (a.misses_h2d -| b.misses_h2d) + (a.dual_stage_staged -| b.dual_stage_staged);
                const d_tot = d_hits + d_cold;
                const d_bytes = (a.bytes_h2d -| b.bytes_h2d) + (a.dual_stage_bytes_h2d -| b.dual_stage_bytes_h2d);
                const hit_pct: f64 = if (d_tot > 0) @as(f64, @floatFromInt(d_hits)) * 100.0 / @as(f64, @floatFromInt(d_tot)) else 0.0;
                const uniq_cold_l: f64 = @as(f64, @floatFromInt(d_cold)) / n_lay_f;
                const h2d_mb: f64 = @as(f64, @floatFromInt(d_bytes)) / (1024.0 * 1024.0);
                const h2d_s: f64 = (p_acc[8] + p_acc[10]) / 1000.0;
                const h2d_gbps: f64 = if (h2d_s > 1.0e-6) (@as(f64, @floatFromInt(d_bytes)) / 1.0e9) / h2d_s else 0.0;
                if (d_tot == 0 and p_acc[10] > 0.0) {
                    std.debug.print(
                        "[{s} m={d} pos={d} path=eager] engram_gpu={d:.2}ms qkv={d:.2}ms comp_idx={d:.2}ms mla={d:.2}ms wo={d:.2}ms ar1={d:.2}ms router={d:.2}ms ffn_sh={d:.2}ms moe_stage_h2d={d:.2}ms moe_res={d:.2}ms moe_cold={d:.2}ms moe_combine={d:.2}ms ar2={d:.2}ms lm={d:.2}ms | sum={d:.2}ms | moe=pcie_direct\n",
                        .{ tag, m_tokens, start_pos, p_acc[0], p_acc[1], p_acc[2], p_acc[3], p_acc[4], p_acc[5], p_acc[6], p_acc[7], p_acc[8], p_acc[9], p_acc[10], p_acc[11], p_acc[12], p_acc[13], sum_ms },
                    );
                } else {
                    std.debug.print(
                        "[{s} m={d} pos={d} path=eager] engram_gpu={d:.2}ms qkv={d:.2}ms comp_idx={d:.2}ms mla={d:.2}ms wo={d:.2}ms ar1={d:.2}ms router={d:.2}ms ffn_sh={d:.2}ms moe_stage_h2d={d:.2}ms moe_res={d:.2}ms moe_cold={d:.2}ms moe_combine={d:.2}ms ar2={d:.2}ms lm={d:.2}ms | sum={d:.2}ms | moe_hits={d}/{d} ({d:.1}%) uniq_cold/L={d:.1} h2d={d:.1}MB ({d:.2}GB/s)\n",
                        .{ tag, m_tokens, start_pos, p_acc[0], p_acc[1], p_acc[2], p_acc[3], p_acc[4], p_acc[5], p_acc[6], p_acc[7], p_acc[8], p_acc[9], p_acc[10], p_acc[11], p_acc[12], p_acc[13], sum_ms, d_hits, d_tot, hit_pct, uniq_cold_l, h2d_mb, h2d_gbps },
                    );
                }
            } else {
                std.debug.print(
                    "[{s} m={d} pos={d} path=eager] engram_gpu={d:.2}ms qkv={d:.2}ms comp_idx={d:.2}ms mla={d:.2}ms wo={d:.2}ms ar1={d:.2}ms router={d:.2}ms ffn_sh={d:.2}ms moe_stage_h2d={d:.2}ms moe_res={d:.2}ms moe_cold={d:.2}ms moe_combine={d:.2}ms ar2={d:.2}ms lm={d:.2}ms | sum={d:.2}ms | moe=resident\n",
                    .{ tag, m_tokens, start_pos, p_acc[0], p_acc[1], p_acc[2], p_acc[3], p_acc[4], p_acc[5], p_acc[6], p_acc[7], p_acc[8], p_acc[9], p_acc[10], p_acc[11], p_acc[12], p_acc[13], sum_ms },
                );
            }
        }
    }

    fn getOrInitKvGraphSet(self: *Runner, kv: *const KvState) *KvDecodeGraphSet {
        for (&self.decode_graphs) |*gs| {
            if (gs.kv_window_va == kv.window_va) return gs;
        }
        for (&self.decode_graphs) |*gs| {
            if (gs.kv_window_va == 0) {
                gs.kv_window_va = kv.window_va;
                return gs;
            }
        }
        const slot = self.next_graph_slot % self.decode_graphs.len;
        self.next_graph_slot += 1;
        self.decode_graphs[slot].deinit(self.allocator);
        self.decode_graphs[slot].kv_window_va = kv.window_va;
        return &self.decode_graphs[slot];
    }

    fn getOrInitKvVerifyGraphSet(self: *Runner, kv: *const KvState) *KvVerifyGraphSet {
        for (&self.verify_graphs) |*gs| {
            if (gs.kv_window_va == kv.window_va) return gs;
        }
        for (&self.verify_graphs) |*gs| {
            if (gs.kv_window_va == 0) {
                gs.kv_window_va = kv.window_va;
                return gs;
            }
        }
        const slot = self.next_verify_graph_slot % self.verify_graphs.len;
        self.next_verify_graph_slot += 1;
        self.verify_graphs[slot].deinit(self.allocator);
        self.verify_graphs[slot].kv_window_va = kv.window_va;
        return &self.verify_graphs[slot];
    }

    fn getOrInitMegaSessionSet(self: *Runner, kv: *const KvState) *MegaKvSessionSet {
        for (&self.mega_sessions) |*ms| {
            if (ms.kv_window_va == kv.window_va) return ms;
        }
        for (&self.mega_sessions) |*ms| {
            if (ms.kv_window_va == 0) {
                ms.kv_window_va = kv.window_va;
                return ms;
            }
        }
        const slot = self.next_mega_slot % self.mega_sessions.len;
        self.next_mega_slot += 1;
        self.mega_sessions[slot].deinit();
        self.mega_sessions[slot].kv_window_va = kv.window_va;
        return &self.mega_sessions[slot];
    }

    fn hi2DescVaOrZero(mat: weights_mod.Ds41Mat) ?u64 {
        return switch (mat) {
            .hi2v6 => |m| m.desc_va,
            else => null,
        };
    }

    fn buildMegaRankConfig(
        self: *Runner,
        rk: *const RankState,
        rkv: *const RankKvState,
        kv: *const KvState,
        m_cap: u32,
        out_layers: []megakernel.Hix2Ds41MegaLayerDesc,
        out_ext_engram: *bool,
    ) ?megakernel.Hix2Ds41MegaState {
        out_ext_engram.* = false;
        if (self.is_metal or kv.kv_ring_active) return null;
        if (rk.w.quant_mode != .hi2_v6 or rk.w.has_offloaded_moe or rk.w.expert_pager != null) return null;
        if (kv.n_owners > megakernel.MEGA_MAX_COMPRESS_LEVELS) return null;
        if (rk.mega_argmax_val_va == 0 or rk.mega_argmax_idx_va == 0) return null;
        if (out_layers.len != rk.w.layers.len or rk.w.layers.len == 0) return null;

        const mc = &rk.w.mc;
        if (mc.index_source_layer_ids_len > megakernel.MEGA_MAX_INDEX_LEVELS) return null;
        const tp_plan = rk.w.tp_plan;
        const gpu_info = self.device.gpuInfo(rk.dev_idx);
        const mega_ctas = megakernel.resolveMegaCtas(gpu_info);
        const mla_sk = selectMlaSplitK(rk.live_cus, tp_plan.n_heads_local, m_cap, mc.indexer_budget, rk.mla_max_split_k);
        const ep_world: u32 = tp_plan.moe_ep_world;
        const ep_rank: u32 = tp_plan.moe_ep_rank;
        var st = megakernel.buildStateBase(mc, kv.window_cap, mega_ctas, mla_sk, tp_plan.tp_world, tp_plan.tp_rank, ep_world, ep_rank, self.rcfg.allow_no_engram);
        st.n_heads_local = tp_plan.n_heads_local;
        st.o_groups_local = tp_plan.o_groups_local;
        st.n_experts_local = tp_plan.n_experts_local;
        st.moe_inter_local = tp_plan.moe_inter_local;
        st.shared_inter_local = tp_plan.shared_inter_local;
        st.head_vocab_local = tp_plan.head_vocab_local;
        st.head_vocab_offset = tp_plan.head_vocab_offset;

        if (rk.w.embed_is_bf16) st.state_flags |= megakernel.ST_EMBED_BF16;
        if (rk.w.norm_is_bf16) st.state_flags |= megakernel.ST_FINAL_NORM_BF16;
        if (rk.w.head_is_bf16) st.state_flags |= megakernel.ST_HEAD_BF16;
        if (kv.main_kv_is_i8) st.state_flags |= megakernel.ST_MAIN_KV_I8;

        if (self.tp_group) |*tp| {
            st.p2p_state_va = tp.state_vas[rk.rank];
            const hier_allowed = switch (tp.hier_mode) {
                .off => false,
                .on => true,
                .auto => (tp.hier_group_size >= 2),
            };
            const hier_g: u32 = if (!hier_allowed)
                0
            else if (tp.hier_group_size >= 2 and tp.hier_group_size <= tp.world)
                tp.hier_group_size
            else if (tp.hier_mode == .on and tp.world >= 4 and (tp.world & 1) == 0)
                tp.world / 2
            else
                0;
            st.state_flags |= megakernel.encodeHierGroupFlag(hier_g);
        } else {
            st.p2p_state_va = 0;
        }
        st.profile_va = if (rk.rank < self.mega_rank_profile_vas.len and self.mega_rank_profile_vas[rk.rank] != 0)
            self.mega_rank_profile_vas[rk.rank]
        else if (rk.rank == 0)
            self.mega_profile_va
        else
            0;
        st.embed_va = rk.w.embed_va;
        st.final_norm_va = rk.w.norm_va;
        st.head_va = rk.w.head_va;
        st.head_desc_va = 0;

        for (0..kv.n_owners) |oi| {
            st.main_kv_vas[oi] = rkv.main_kv_vas[oi];
            st.index_k_vas[oi] = rkv.index_k_vas[oi];
            st.partial_kv_vas[oi] = rkv.partial_kv_vas[oi];
            st.partial_gate_vas[oi] = rkv.partial_gate_vas[oi];
        }
        const n_sel_slots = @min(rk.selected_slots.len, megakernel.MEGA_MAX_INDEX_LEVELS);
        for (0..n_sel_slots) |oi| {
            st.selected_slots_vas[oi] = rk.selected_slots[oi];
        }

        st.res_va = rk.res_va;
        st.gates_va = rk.gates_va;
        st.prev_gates_va = rk.prev_gates_va;
        st.mhc_part_va = rk.mhc_part_va;
        st.norm_out_va = rk.norm_out_va;
        st.x_i8_va = rk.x_i8_va;
        st.x_sc_va = rk.x_sc_va;
        st.x_i8_alt_va = rk.x_i8_alt_va;
        st.x_sc_alt_va = rk.x_sc_alt_va;
        st.qr_va = rk.qr_va;
        st.q_va = rk.q_va;
        st.kv_va = rk.kv_va;
        st.comp_kv_tmp_va = rk.comp_kv_tmp_va;
        st.comp_gate_tmp_va = rk.comp_gate_tmp_va;
        st.q_idx_va = rk.q_idx_va;
        st.w_idx_va = rk.w_idx_va;
        st.scores_va = rk.scores_va;
        st.cand_mask_va = rk.cand_mask_va;
        st.mla_part_o_va = rk.mla_part_o_va;
        st.mla_part_lse_va = rk.mla_part_lse_va;
        st.o_va = rk.o_va;
        st.grouped_va = rk.grouped_va;
        st.delta_va = rk.delta_va;
        st.router_sc_va = rk.router_sc_va;
        st.router_ch_va = rk.router_ch_va;
        st.router_ids_va = rk.eids_va;
        st.router_wts_va = rk.eweights_va;
        st.gate_buf_va = rk.gate_buf_va;
        st.up_buf_va = rk.up_buf_va;
        st.routed_out_va = rk.routed_out_va;
        st.shared_out_va = rk.shared_out_va;
        st.final_h_va = rk.hidden_last_va;
        st.logits_va = rk.logits_s.va;
        st.argmax_val_va = rk.mega_argmax_val_va;
        st.argmax_idx_va = rk.mega_argmax_idx_va;
        st.engram_emb_va = rk.engram_emb_va;
        st.engram_kv_va = rk.engram_kv_va;
        st.score_stride = @intCast(maxCompressedLen(mc, self.rcfg.max_seq_len));
        st.dspark_taps_va = self.rank_dspark_taps_va[rk.rank];
        st.dspark_n_taps = if (rk.w.mtp) |*mw| mw.n_taps else 0;

        for (rk.w.layers, 0..) |*lay, li| {
            var d = megakernel.Hix2Ds41MegaLayerDesc{
                .compress_ratio = lay.compress_ratio,
                .kv_source_slot = @intCast(lay.kv_source_slot orelse 0),
                .index_source_slot = @intCast(lay.index_source_slot orelse 0),
                .hc_attn_fn_va = lay.hc_attn.fn_va,
                .hc_attn_base_va = lay.hc_attn.base_va,
                .hc_attn_scale_va = lay.hc_attn.scale_va,
                .hc_ffn_fn_va = lay.hc_ffn.fn_va,
                .hc_ffn_base_va = lay.hc_ffn.base_va,
                .hc_ffn_scale_va = lay.hc_ffn.scale_va,
                .attn_norm_va = lay.attn_norm_va,
                .q_norm_va = lay.q_norm_va,
                .kv_norm_va = lay.kv_norm_va,
                .attn_sink_va = lay.attn_sink_va,
                .wq_a_desc_va = hi2DescVaOrZero(lay.wq_a) orelse return null,
                .wq_b_desc_va = hi2DescVaOrZero(lay.wq_b) orelse return null,
                .wkv_desc_va = hi2DescVaOrZero(lay.wkv) orelse return null,
                .wo_a_descs_va = lay.wo_a_descs_va,
                .wo_b_desc_va = hi2DescVaOrZero(lay.wo_b) orelse return null,
                .ffn_norm_va = lay.ffn_norm_va,
                .gate_w_va = lay.gate_w_va,
                .gate_bias_va = lay.gate_bias_va,
                .kv_window_va = rkv.window_va + li * @as(usize, kv.window_cap) * @as(usize, mc.head_dim) * 2,
            };
            if (d.wo_a_descs_va == 0) return null;
            if (lay.attn_norm_is_bf16) d.flags |= megakernel.LAY_ATTN_NORM_BF16;
            if (lay.q_norm_is_bf16) d.flags |= megakernel.LAY_Q_NORM_BF16;
            if (lay.kv_norm_is_bf16) d.flags |= megakernel.LAY_KV_NORM_BF16;
            if (lay.ffn_norm_is_bf16) d.flags |= megakernel.LAY_FFN_NORM_BF16;
            if (lay.gate_w_is_bf16) d.flags |= megakernel.LAY_GATE_W_BF16;
            if (lay.is_kv_source) d.flags |= megakernel.LAY_IS_KV_SOURCE;
            if (lay.is_index_source) d.flags |= megakernel.LAY_IS_INDEX_SOURCE;
            if (mc.candidate_source_layer_id >= 0) {
                const src_lid: usize = @intCast(mc.candidate_source_layer_id);
                if (li == src_lid) d.flags |= megakernel.LAY_IS_CAND_SOURCE;
                if (li > src_lid) d.flags |= megakernel.LAY_USE_CAND_MASK;
            }
            if (lay.compressor) |*comp| {
                d.comp_wkv_desc_va = hi2DescVaOrZero(comp.wkv) orelse return null;
                if (comp.wgate) |wg| {
                    d.comp_wgate_desc_va = hi2DescVaOrZero(wg) orelse return null;
                    d.flags |= megakernel.LAY_HAS_WGATE;
                }
                d.comp_norm_va = comp.norm_va;
                if (comp.norm_is_bf16) d.flags |= megakernel.LAY_COMP_NORM_BF16;
            }
            if (lay.indexer) |*idx| {
                d.idx_wq_b_desc_va = hi2DescVaOrZero(idx.wq_b) orelse return null;
                d.idx_wproj_desc_va = hi2DescVaOrZero(idx.weights_proj) orelse return null;
                if (idx.wk) |wk| d.idx_wk_desc_va = hi2DescVaOrZero(wk) orelse return null;
                d.idx_k_norm_va = idx.k_norm_va;
                if (idx.k_norm_is_bf16) d.flags |= megakernel.LAY_IDX_K_NORM_BF16;
            }
            if (tp_plan.shared_active) {
                d.flags |= megakernel.LAY_SHARED_ACTIVE;
                d.shared_w1_desc_va = hi2DescVaOrZero(lay.shared_w1 orelse return null) orelse return null;
                d.shared_w3_desc_va = hi2DescVaOrZero(lay.shared_w3 orelse return null) orelse return null;
                d.shared_w2_desc_va = hi2DescVaOrZero(lay.shared_w2 orelse return null) orelse return null;
                if (li == 0) {
                    if (lay.shared_w2) |sw2| st.shared_w2_col_off = sw2.colOff();
                }
            }
            switch (lay.experts) {
                .hi2v6 => |eb| {
                    if (eb.offloaded) return null;
                    if (eb.is_ep) d.flags |= megakernel.LAY_MOE_IS_EP;
                    d.moe_w1_descs_va = eb.w1_descs_va;
                    d.moe_w3_descs_va = eb.w3_descs_va;
                    d.moe_w2_descs_va = eb.w2_descs_va;
                    if (li == 0) st.moe_w2_col_off = eb.w2_col_off;
                },
                .mxfp, .trellismx, .fitq2 => return null,
            }
            if (ds41_cfg.dsparkTargetSlotForLayer(mc, @intCast(li))) |tap_idx| {
                if (st.dspark_taps_va != 0 and st.dspark_n_taps > 0) {
                    d.flags |= megakernel.LAY_DSPARK_TAP;
                    d.pad0 = @intCast(tap_idx);
                }
            }
            if (!self.rcfg.allow_no_engram) {
                if (lay.engram) |*el| {
                    if (el.wkv != .mxfp) return null;
                    if (el.wkv_sharded) {
                        // Run TP-sharded Engram + allGatherRowsF16Async on host between megakernel slices.
                        out_ext_engram.* = true;
                    } else {
                        const er = if (rk.w.engram) |*e| e else return null;
                        d.flags |= megakernel.LAY_HAS_ENGRAM;
                        d.engram_slot = @intCast(el.slot);
                        d.engram_n_hash_cols = @intCast(er.layout.layers[el.slot].n_hash_cols);
                        d.engram_head_dim = el.embed_head_dim;
                        d.engram_wkv_q_va = el.wkv.mxfp.q_va;
                        d.engram_wkv_sc_va = el.wkv.mxfp.sc_va;
                        d.engram_qk_weight_va = el.qk_weight_va;
                        d.engram_raw_q_va[0] = rk.engram_raw_q_s[0][el.slot].va;
                        d.engram_raw_q_va[1] = rk.engram_raw_q_s[1][el.slot].va;
                        d.engram_raw_sc_va[0] = rk.engram_raw_sc_s[0][el.slot].va;
                        d.engram_raw_sc_va[1] = rk.engram_raw_sc_s[1][el.slot].va;
                    }
                }
            }
            out_layers[li] = d;
        }
        return st;
    }

    fn runExternalEngramLayer(
        self: *Runner,
        li: usize,
        m_tokens: u32,
        engram_buf_idx: u1,
    ) !void {
        const mc = &self.ranks[0].w.mc;
        const h: u32 = mc.hidden_size;
        const hc: u32 = @max(mc.hc_count, 4);
        const eps: f32 = mc.rms_norm_eps;
        const el0 = self.ranks[0].w.layers[li].engram orelse return;
        for (self.ranks) |*rk| {
            const el = rk.w.layers[li].engram.?;
            const er = &rk.w.engram.?;
            const n_cols: u32 = @intCast(er.layout.layers[el.slot].n_hash_cols);
            const dst_kv_va = if (el.wkv_sharded) rk.engram_kv_shard_va else rk.engram_kv_va;
            try self.sub(rk, rk.engram_dequant_k.?, .{ m_tokens * n_cols, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EngramDequantArgs{
                .raw_q_va = rk.engram_raw_q_s[engram_buf_idx][el.slot].va,
                .raw_sc_va = rk.engram_raw_sc_s[engram_buf_idx][el.slot].va,
                .out_f16_va = rk.engram_emb_va,
                .token_mask_va = 0,
                .m_tokens = m_tokens,
                .n_hash_cols = n_cols,
                .head_dim = el.embed_head_dim,
                .pad0 = 0,
            });
            try mtp_mod.launchMxfp8Matmul(self.device, rk.q, &rk.mk_opt.?, el.wkv.mxfp, rk.engram_emb_va, m_tokens, dst_kv_va);
        }
        if (el0.wkv_sharded and self.ranks.len > 1) {
            const w = self.ranks.len;
            var in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
            var out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
            for (0..w) |ri| {
                in_vas[ri] = self.ranks[ri].engram_kv_shard_va;
                out_vas[ri] = self.ranks[ri].engram_kv_va;
            }
            try self.tp_group.?.allGatherRowsF16Async(in_vas[0..w], out_vas[0..w], m_tokens, el0.wkv.rows(), self.tp_queues[0..w]);
        }
        for (self.ranks) |*rk| {
            const el = rk.w.layers[li].engram.?;
            try self.sub(rk, rk.engram_gate_k.?, .{ m_tokens, hc, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EngramGateArgs{
                .res_va = rk.res_va,
                .kv_va = rk.engram_kv_va,
                .qk_weight_va = el.qk_weight_va,
                .token_mask_va = 0,
                .m_tokens = m_tokens,
                .hc_mult = hc,
                .hidden = h,
                .res_is_f32 = 1,
                .rms_eps = eps,
                .clamp_value = 1e-6,
                .inv_sqrt_dim = 1.0 / @sqrt(@as(f32, @floatFromInt(h))),
                .pad1 = 0,
            });
        }
        try self.syncAll();
    }

    fn executeMegaExtEngramSlices(
        self: *Runner,
        sessions: anytype,
        tokens: []const u32,
        start_pos: u32,
        pkt_flags: u32,
        engram_buf_idx: u1,
    ) !megakernel.StepResult {
        const mc = &self.ranks[0].w.mc;
        const nl: u32 = mc.num_hidden_layers;
        const eng_ids = megakernel.resolveEngramLayerIds(mc);
        const e0: u32 = @min(eng_ids.e0, nl);
        const e1: u32 = @min(eng_ids.e1, nl);
        var segs = megakernel.planEngramSegments(nl, e0, e1, false, false);
        // External host Engram layers clear LAY_HAS_ENGRAM, so drop WAIT_ENGRAM.
        for (&segs) |*seg| seg.flags &= ~megakernel.SLICE_FLAG_WAIT_ENGRAM;

        var seqs: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        const m_tokens: u32 = @intCast(tokens.len);

        // Segment 0: embed + [0, e0)
        for (self.ranks, 0..) |*rk, ri| {
            seqs[ri] = try sessions[ri].?.submitSingleSlice(rk.q, rk.sig_ptr, segs[0], tokens, start_pos, pkt_flags);
        }
        for (self.ranks) |*rk| {
            try self.device.waitSignal(rk.q, rk.sig_ptr, @as(u64, megakernel.MEGA_TIMEOUT_MS + 3000) * 1_000_000);
        }
        if (self.prof_session) |ps| {
            ps.endKernelTraceStep(self.ranks[0].dev_idx, true);
            ps.beginKernelTraceStep();
        }
        if (e0 < nl) {
            try self.runExternalEngramLayer(e0, m_tokens, engram_buf_idx);
        }

        // Segment 1: [e0, e1)
        if (segs[1].layer_begin < segs[1].layer_end) {
            for (self.ranks, 0..) |*rk, ri| {
                seqs[ri] = try sessions[ri].?.submitSingleSlice(rk.q, rk.sig_ptr, segs[1], tokens, start_pos, pkt_flags);
            }
            for (self.ranks) |*rk| {
                try self.device.waitSignal(rk.q, rk.sig_ptr, @as(u64, megakernel.MEGA_TIMEOUT_MS + 3000) * 1_000_000);
            }
            if (self.prof_session) |ps| {
                ps.endKernelTraceStep(self.ranks[0].dev_idx, true);
                ps.beginKernelTraceStep();
            }
        }
        if (e1 < nl) {
            try self.runExternalEngramLayer(e1, m_tokens, engram_buf_idx);
        }

        // Segment 2: [e1, nl) + LM head
        for (self.ranks, 0..) |*rk, ri| {
            seqs[ri] = try sessions[ri].?.submitSingleSlice(rk.q, rk.sig_ptr, segs[2], tokens, start_pos, pkt_flags);
        }
        var res0: megakernel.StepResult = undefined;
        for (self.ranks, 0..) |*rk, ri| {
            const res = try sessions[ri].?.finishStep(rk.q, rk.sig_ptr, seqs[ri]);
            if (res.status != megakernel.STATUS_OK) return error.MegakernelAborted;
            if (ri == 0) res0 = res;
        }
        return res0;
    }

    fn isMegaEnabled(self: *const Runner, kv: *const KvState) bool {
        if (self.is_metal or kv.kv_ring_active or kv.main_kv_is_rkv or self.act_prog != null or self.resid_capture != null or self.expert_profile_sampler != null) return false;
        if (self.steer) |*st| {
            if (st.plan.enabled) return false;
        }
        const rk0 = &self.ranks[0];
        if (rk0.engram_fitq2 != null or rk0.fitq2_expert_forward != null or rk0.dense_fitq2 != null) return false;
        if (rk0.w.quant_mode == .trellismx or rk0.w.has_offloaded_moe or rk0.w.expert_pager != null) return false;
        return switch (self.mega_mode) {
            .off => false,
            .on => true,
            .auto => false,
        };
    }

    fn tryRunMegaDecodeM1(
        self: *Runner,
        kv: *KvState,
        tok: u32,
        start_pos: u32,
        engram_buf_idx: u1,
        engram_ready: bool,
    ) !?u32 {
        if (!self.isMegaEnabled(kv)) return null;
        const ms = self.getOrInitMegaSessionSet(kv);
        if (ms.init_m1_failed) return null;
        if (ms.m1[0] == null) {
            const is_tp = (self.ranks.len > 1);
            const lay_buf = try self.allocator.alloc(megakernel.Hix2Ds41MegaLayerDesc, self.ranks[0].w.layers.len);
            defer self.allocator.free(lay_buf);
            var any_ext = false;
            for (self.ranks, 0..) |*rk, ri| {
                const dec_k = if (is_tp) rk.k.mega_decode_tp_k else rk.k.mega_decode_k;
                const slc_k = rk.k.mega_slice_tp_k orelse dec_k;
                if (dec_k == null or slc_k == null) {
                    ms.init_m1_failed = true;
                    return null;
                }
                var rk_ext = false;
                const st = self.buildMegaRankConfig(rk, &kv.ranks[ri], kv, 1, lay_buf, &rk_ext) orelse {
                    ms.init_m1_failed = true;
                    return null;
                };
                if (rk_ext) any_ext = true;
                ms.m1[ri] = megakernel.Ds41MegakernelSession.init(
                    self.allocator,
                    self.device,
                    rk.dev_idx,
                    self.device.gpuInfo(rk.dev_idx),
                    dec_k.?,
                    slc_k.?,
                    st,
                    lay_buf,
                    is_tp,
                    self.rcfg.allow_no_engram or rk_ext,
                ) catch |err| {
                    std.debug.print("[dsv41-mega] M=1 init fallback on rank {d}: {s}\n", .{ ri, @errorName(err) });
                    for (0..ri) |j| {
                        if (ms.m1[j]) |*s| s.deinit();
                        ms.m1[j] = null;
                    }
                    ms.init_m1_failed = true;
                    return null;
                };
                ms.n_ranks = @max(ms.n_ranks, ri + 1);
            }
            ms.ext_engram_m1 = any_ext;
        }
        var pkt_flags: u32 = if (engram_buf_idx != 0) megakernel.PKT_FLAG_ENGRAM_BUF1 else 0;
        if (engram_ready) pkt_flags |= megakernel.PKT_FLAG_ENGRAM_READY;
        const toks = [_]u32{tok};
        if (ms.ext_engram_m1) {
            const res = try self.executeMegaExtEngramSlices(&ms.m1, &toks, start_pos, pkt_flags, engram_buf_idx);
            self.total_megakernel_steps += 1;
            return res.preds[0];
        }
        var seqs: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (self.ranks, 0..) |*rk, ri| {
            seqs[ri] = try ms.m1[ri].?.submitStep(rk.q, rk.sig_ptr, &toks, start_pos, pkt_flags, engram_ready);
        }
        var res0: megakernel.StepResult = undefined;
        for (self.ranks, 0..) |*rk, ri| {
            const res = try ms.m1[ri].?.finishStep(rk.q, rk.sig_ptr, seqs[ri]);
            if (res.status != megakernel.STATUS_OK) return error.MegakernelAborted;
            if (ri == 0) res0 = res;
        }
        if (self.prof_phases) {
            std.debug.print(
                "[DSV41-MEGA-PROF m=1 pos={d} path=mega] unavailable (EnableProfile=false)\n",
                .{start_pos},
            );
        }
        self.total_megakernel_steps += 1;
        return res0.preds[0];
    }

    fn tryRunMegaVerify(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        want_full_logits: bool,
        engram_buf_idx: u1,
        engram_ready: bool,
        out_argmax: []u32,
    ) !bool {
        if (!self.isMegaEnabled(kv)) return false;
        if (tokens.len == 0 or tokens.len > 8) return false;
        const use_m6 = (tokens.len <= 6);
        const ms = self.getOrInitMegaSessionSet(kv);
        if (use_m6 and ms.init_m6_failed) return false;
        if (!use_m6 and ms.init_m8_failed) return false;

        const pkt_flags: u32 = (if (want_full_logits) megakernel.PKT_FLAG_FULL_LOGITS else 0) |
            (if (engram_buf_idx != 0) megakernel.PKT_FLAG_ENGRAM_BUF1 else 0) |
            (if (engram_ready) megakernel.PKT_FLAG_ENGRAM_READY else 0);
        const is_tp = (self.ranks.len > 1);
        var seqs: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);

        if (use_m6) {
            if (ms.m6[0] == null) {
                const lay_buf = try self.allocator.alloc(megakernel.Hix2Ds41MegaLayerDesc, self.ranks[0].w.layers.len);
                defer self.allocator.free(lay_buf);
                var any_ext = false;
                for (self.ranks, 0..) |*rk, ri| {
                    const vk = rk.k.mega_verify_m6_tp_k;
                    const slc_k = rk.k.mega_verify_slice_m6_tp_k orelse vk;
                    if (vk == null or slc_k == null) {
                        ms.init_m6_failed = true;
                        return false;
                    }
                    var rk_ext = false;
                    const st = self.buildMegaRankConfig(rk, &kv.ranks[ri], kv, 6, lay_buf, &rk_ext) orelse {
                        ms.init_m6_failed = true;
                        return false;
                    };
                    if (rk_ext) {
                        if (rk.k.mega_verify_slice_m6_tp_k == null) {
                            ms.init_m6_failed = true;
                            return false;
                        }
                        any_ext = true;
                    }
                    ms.m6[ri] = megakernel.Ds41VerifyMegakernelSession.init(
                        self.allocator,
                        self.device,
                        rk.dev_idx,
                        self.device.gpuInfo(rk.dev_idx),
                        vk.?,
                        slc_k.?,
                        st,
                        lay_buf,
                        is_tp,
                        self.rcfg.allow_no_engram or rk_ext,
                    ) catch |err| {
                        std.debug.print("[dsv41-mega] verify M6 init fallback on rank {d}: {s}\n", .{ ri, @errorName(err) });
                        for (0..ri) |j| {
                            if (ms.m6[j]) |*s| s.deinit();
                            ms.m6[j] = null;
                        }
                        ms.init_m6_failed = true;
                        return false;
                    };
                    ms.n_ranks = @max(ms.n_ranks, ri + 1);
                }
                ms.ext_engram_m6 = any_ext;
            }
            if (ms.ext_engram_m6) {
                const res = try self.executeMegaExtEngramSlices(&ms.m6, tokens, start_pos, pkt_flags, engram_buf_idx);
                @memcpy(out_argmax, res.preds[0..tokens.len]);
                self.total_megakernel_steps += 1;
                return true;
            }
            for (self.ranks, 0..) |*rk, ri| {
                seqs[ri] = try ms.m6[ri].?.submitStep(rk.q, rk.sig_ptr, tokens, start_pos, pkt_flags, engram_ready);
            }
            for (self.ranks, 0..) |*rk, ri| {
                const res = try ms.m6[ri].?.finishStep(rk.q, rk.sig_ptr, seqs[ri]);
                if (res.status != megakernel.STATUS_OK) return error.MegakernelAborted;
                if (ri == 0) @memcpy(out_argmax, res.preds[0..tokens.len]);
            }
            self.total_megakernel_steps += 1;
            return true;
        }

        if (ms.m8[0] == null) {
            const lay_buf = try self.allocator.alloc(megakernel.Hix2Ds41MegaLayerDesc, self.ranks[0].w.layers.len);
            defer self.allocator.free(lay_buf);
            var any_ext = false;
            for (self.ranks, 0..) |*rk, ri| {
                const vk = rk.k.mega_verify_m8_tp_k;
                const slc_k = rk.k.mega_verify_slice_m8_tp_k orelse vk;
                if (vk == null or slc_k == null) {
                    ms.init_m8_failed = true;
                    return false;
                }
                var rk_ext = false;
                const st = self.buildMegaRankConfig(rk, &kv.ranks[ri], kv, 8, lay_buf, &rk_ext) orelse {
                    ms.init_m8_failed = true;
                    return false;
                };
                if (rk_ext) {
                    if (rk.k.mega_verify_slice_m8_tp_k == null) {
                        ms.init_m8_failed = true;
                        return false;
                    }
                    any_ext = true;
                }
                ms.m8[ri] = megakernel.Ds41VerifyM8MegakernelSession.init(
                    self.allocator,
                    self.device,
                    rk.dev_idx,
                    self.device.gpuInfo(rk.dev_idx),
                    vk.?,
                    slc_k.?,
                    st,
                    lay_buf,
                    is_tp,
                    self.rcfg.allow_no_engram or rk_ext,
                ) catch |err| {
                    std.debug.print("[dsv41-mega] verify M8 init fallback on rank {d}: {s}\n", .{ ri, @errorName(err) });
                    for (0..ri) |j| {
                        if (ms.m8[j]) |*s| s.deinit();
                        ms.m8[j] = null;
                    }
                    ms.init_m8_failed = true;
                    return false;
                };
                ms.n_ranks = @max(ms.n_ranks, ri + 1);
            }
            ms.ext_engram_m8 = any_ext;
        }
        if (ms.ext_engram_m8) {
            const res = try self.executeMegaExtEngramSlices(&ms.m8, tokens, start_pos, pkt_flags, engram_buf_idx);
            @memcpy(out_argmax, res.preds[0..tokens.len]);
            self.total_megakernel_steps += 1;
            return true;
        }
        for (self.ranks, 0..) |*rk, ri| {
            seqs[ri] = try ms.m8[ri].?.submitStep(rk.q, rk.sig_ptr, tokens, start_pos, pkt_flags, engram_ready);
        }
        for (self.ranks, 0..) |*rk, ri| {
            const res = try ms.m8[ri].?.finishStep(rk.q, rk.sig_ptr, seqs[ri]);
            if (res.status != megakernel.STATUS_OK) return error.MegakernelAborted;
            if (ri == 0) @memcpy(out_argmax, res.preds[0..tokens.len]);
        }
        self.total_megakernel_steps += 1;
        return true;
    }

    pub fn forwardStep(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        capture_dspark_taps: bool,
    ) !u32 {
        return self.forwardStepWithPrefetch(kv, tokens, start_pos, ngram_opt, capture_dspark_taps, null);
    }

    pub fn forwardStepWithPrefetch(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        capture_dspark_taps: bool,
        next_prefetch: ?EngramPrefetchHint,
    ) !u32 {
        return self.forwardStepWithPrefetchAlpha(kv, tokens, start_pos, ngram_opt, capture_dspark_taps, next_prefetch, null);
    }

    pub fn forwardStepWithPrefetchAlpha(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        capture_dspark_taps: bool,
        next_prefetch: ?EngramPrefetchHint,
        req_alpha: ?f32,
    ) !u32 {
        return self.forwardStepWithPrefetchOpts(kv, tokens, start_pos, ngram_opt, capture_dspark_taps, next_prefetch, req_alpha, false);
    }

    /// Opt-in LOSSY prefix forward (`--approx-prefill`): runs only layers `[0, prefix_layers)`
    /// to populate shared KV/index sources without executing upper layers or the LM head.
    pub fn forwardPrefixStep(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        prefix_layers: usize,
        next_prefetch: ?EngramPrefetchHint,
        req_alpha: ?f32,
    ) !void {
        const rk0 = &self.ranks[0];
        if (tokens.len == 0 or tokens.len > self.rcfg.max_chunk) return error.InvalidArgs;
        if (prefix_layers == 0 or prefix_layers >= rk0.w.mc.num_hidden_layers) return error.InvalidArgs;
        self.cancelPrefetchEngram();
        const active_buf: u1 = 0;
        if (!self.rcfg.allow_no_engram and rk0.w.engram != null) {
            try self.prepareEngram(tokens, start_pos, ngram_opt, null);
        }
        for (self.ranks) |*rk| {
            try rk.scratch_arena.copyIn(self.device, rk.ids_s, std.mem.sliceAsBytes(tokens));
        }
        const steer_ctx = try self.prepareSteerUniform(@intCast(tokens.len), req_alpha, true);
        const fitq2_stage = tokens.len >= 256 and if (rk0.w.fitq2_pager) |pager| pager.canUsePrefillDualStage() else false;
        errdefer if (fitq2_stage) {
            self.syncAll() catch {};
            for (self.ranks) |*rk| rk.w.fitq2_pager.?.drainPrefillColdStage(rk.q) catch {};
        };
        try self.runForwardCore(kv, tokens, start_pos, null, false, false, false, active_buf, null, true, null, prefix_layers, fitq2_stage, false, null, steer_ctx, false, .full, 0, prefix_layers, true, false);
        if (self.ranks.len == 1) {
            try self.device.submitBarrier(rk0.q, &.{}, rk0.sig_ptr);
            if (next_prefetch) |np| try self.startPrefetchEngram(kv, np, active_buf ^ 1);
            try self.device.waitSignal(rk0.q, rk0.sig_ptr, 60_000_000_000);
        } else {
            try self.syncAll();
        }
    }

    pub fn forwardStepWithPrefetchOpts(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        capture_dspark_taps: bool,
        next_prefetch: ?EngramPrefetchHint,
        req_alpha: ?f32,
        capture_resid: bool,
    ) !u32 {
        return self.forwardPrefixOrStep(kv, tokens, start_pos, ngram_opt, capture_dspark_taps, next_prefetch, req_alpha, capture_resid, null);
    }

    pub fn forwardPromptPrefix(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        next_prefetch: ?EngramPrefetchHint,
        prefix_layers: usize,
    ) !void {
        const mc = &self.ranks[0].w.mc;
        if (prefix_layers == 0 or prefix_layers >= mc.num_hidden_layers) return error.InvalidArgs;
        if (start_pos == 0) {
            // The first full-depth chunk may read these windows as it rebuilds them.
            const layer_bytes = @as(usize, kv.window_cap) * mc.head_dim * @sizeOf(u16);
            const size = (mc.num_hidden_layers - prefix_layers) * layer_bytes;
            for (kv.ranks[0..kv.n_ranks]) |*rkv| {
                const va = rkv.window_va + prefix_layers * layer_bytes;
                try rkv.arena.zeroSlice(self.allocator, self.device, .{
                    .va = va,
                    .offset = @intCast(va - rkv.arena.buf.va),
                    .size = size,
                });
            }
        }
        _ = try self.forwardPrefixOrStep(kv, tokens, start_pos, ngram_opt, false, next_prefetch, null, false, prefix_layers);
    }

    fn forwardPrefixOrStep(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        capture_dspark_taps: bool,
        next_prefetch: ?EngramPrefetchHint,
        req_alpha: ?f32,
        capture_resid: bool,
        prefix_layers: ?usize,
    ) !u32 {
        if (tokens.len == 0 or tokens.len > self.rcfg.max_chunk) return error.InvalidArgs;
        const rk0 = &self.ranks[0];
        // FITQ2 dense and staged decode loans run eager until graph replay refreshes their dynamic state.
        const do_cap_resid = capture_resid and (self.resid_capture != null);
        const allow_graph = !do_cap_resid and (self.spotlight == null) and !self.prof_phases and self.expert_profile_sampler == null and !rk0.w.has_offloaded_moe and
            (rk0.w.expert_pager == null) and (!self.is_metal or self.ranks.len == 1) and
            rk0.dense_fitq2 == null and rk0.fitq2_decode_stage == null;
        const graph_taps = (self.dspark_taps_va != 0);
        const use_graph = (allow_graph and tokens.len == 1 and start_pos >= 2 and capture_dspark_taps == graph_taps);
        const can_async_engram = (!rk0.w.has_offloaded_moe and !self.prof_phases and !self.rcfg.allow_no_engram and rk0.w.engram != null and (tokens.len >= 16 or ((tokens.len >= 2 or use_graph) and self.ranks.len == 1)));
        var active_buf: u1 = 0;
        var has_async = false;
        var async_ptr: ?*AsyncEngramState = null;
        defer if (has_async) if (async_ptr) |ap| ap.join();

        const t_eng = std.Io.Timestamp.now(self.io, .awake);
        if (!use_graph and self.prefetch_eng.matches(kv.window_va, start_pos, tokens)) {
            if (self.prefetch_eng.scheduled) std.debug.print("[fitq2-round] hit pos={d} rows={d}\n", .{ start_pos, tokens.len });
            active_buf = self.prefetch_eng.buf_idx;
            self.prefetch_eng.active = false;
            has_async = true;
            async_ptr = &self.engram_async_slots[active_buf];
        } else {
            self.cancelPrefetchEngram();
            if (can_async_engram) {
                has_async = try self.startEngramAsync(tokens, start_pos, ngram_opt, null, 0, &self.engram_async_slots[0]);
                if (has_async) async_ptr = &self.engram_async_slots[0];
            } else {
                try self.prepareEngram(tokens, start_pos, ngram_opt, null);
            }
        }
        if ((self.prof_phases and (tokens.len == 1 or tokens.len >= 256)) or (self.prof_prefill and tokens.len >= 16)) {
            const eng_ms = @as(f64, @floatFromInt(t_eng.durationTo(std.Io.Timestamp.now(self.io, .awake)).nanoseconds)) / 1.0e6;
            self.last_engram_host_ms = eng_ms;
            std.debug.print("[DSV41-PROF m={d} pos={d}] engram_host={d:.2}ms\n", .{ tokens.len, start_pos, eng_ms });
        } else {
            self.last_engram_host_ms = 0.0;
        }
        self.last_d2h_sync_ms = 0.0;
        for (self.ranks) |*rk| {
            try rk.scratch_arena.copyIn(self.device, rk.ids_s, std.mem.sliceAsBytes(tokens));
        }

        if (tokens.len == 1 and self.spotlight == null and self.isMegaEnabled(kv)) {
            if (has_async) {
                if (async_ptr) |ap| ap.join();
                has_async = false;
                async_ptr = null;
            }
            const ktrace_md = self.prof_session != null;
            var ktrace_md_done = false;
            if (ktrace_md) self.prof_session.?.beginKernelTraceStep();
            errdefer if (ktrace_md and !ktrace_md_done) self.prof_session.?.endKernelTraceStep(rk0.dev_idx, false);
            const mega_opt = try self.tryRunMegaDecodeM1(kv, tokens[0], start_pos, active_buf, true);
            if (ktrace_md) {
                self.prof_session.?.endKernelTraceStep(rk0.dev_idx, mega_opt != null);
                ktrace_md_done = true;
            }
            if (mega_opt) |mega_tok| {
                self.last_step_path = .mega;
                return mega_tok;
            }
        }

        const steer_ctx = try self.prepareSteerUniform(@intCast(tokens.len), req_alpha, !use_graph);

        if (use_graph) {
            self.last_step_path = .graph;
            const gs = self.getOrInitKvGraphSet(kv);
            const dg = &gs.parity[start_pos & 1];
            if (dg.n_ranks == 0) {
                var cap_ranks: usize = 0;
                errdefer {
                    for (0..cap_ranks) |ri| {
                        self.device.endGraphCapture(self.ranks[ri].q) catch {};
                    }
                    dg.deinit(self.allocator);
                }
                const seg0_bytes: usize = if (self.ranks.len == 1 and has_async) 256 * 1024 else 512 * 1024;
                for (self.ranks, 0..) |*rk, ri| {
                    dg.ranks[ri].segs[0] = try aql_graph.AqlGraph.init(self.allocator, self.device, rk.dev_idx, seg0_bytes);
                    dg.n_ranks += 1;
                    try self.device.beginGraphCapture(rk.q, &(dg.ranks[ri].segs[0].?));
                    cap_ranks += 1;
                }
                try self.runForwardImpl(kv, tokens, start_pos, dg, graph_taps, false, false, 0, null, !can_async_engram, null, null, false, false, null, steer_ctx, false);
                for (0..cap_ranks) |ri| {
                    try self.device.endGraphCapture(self.ranks[ri].q);
                }
                cap_ranks = 0;
            } else {
                for (0..self.ranks.len) |ri| {
                    patchDecodeGraphRank(&dg.ranks[ri], &self.ranks[ri], &kv.ranks[ri], start_pos, &rk0.w.mc);
                }
                self.patchDecodeGraphSteer(dg, start_pos, steer_ctx);
                try self.prepareRingResolveForReplay(dg, kv, start_pos);
            }
            const ktrace_graph = self.prof_session != null;
            var ktrace_graph_done = false;
            if (ktrace_graph) self.prof_session.?.beginKernelTraceStep();
            errdefer if (ktrace_graph and !ktrace_graph_done) self.prof_session.?.endKernelTraceStep(rk0.dev_idx, false);
            if (self.ranks.len == 1) {
                try self.replaySegmentedGraphRank(&self.ranks[0], &dg.ranks[0], async_ptr);
                if (has_async) {
                    if (async_ptr) |ap| ap.join();
                    has_async = false;
                }
            } else {
                var g_ptrs: [abi.HIX2_TP_MAX_WORLD]*const aql_graph.AqlGraph = undefined;
                for (0..self.ranks.len) |ri| g_ptrs[ri] = &(dg.ranks[ri].segs[0].?);
                try aql_graph.validateMultiRankGraphsNonEmpty(g_ptrs[0..self.ranks.len], self.rcfg.enforce_zero_eager_decode);
                for (self.ranks, 0..) |*rk, ri| {
                    try self.device.replayGraph(rk.q, g_ptrs[ri], rk.sig_ptr);
                    self.device.flushQueue(rk.q);
                }
                for (self.ranks) |*rk| {
                    try self.device.waitSignal(rk.q, rk.sig_ptr, 60_000_000_000);
                }
                if (self.tp_group) |*tp| try tp.checkAbort();
            }
            if (ktrace_graph) {
                self.prof_session.?.endKernelTraceStep(rk0.dev_idx, true);
                ktrace_graph_done = true;
            }
        } else {
            self.last_step_path = .eager;
            if (self.spotlight == null and self.expert_profile_sampler == null and self.rcfg.enforce_zero_eager_decode and !self.is_metal and tokens.len == 1 and start_pos >= 2) {
                return error.EagerDecodeForbidden;
            }
            const fitq2_stage = tokens.len >= 256 and if (rk0.w.fitq2_pager) |pager| pager.canUsePrefillDualStage() else false;
            errdefer if (fitq2_stage) {
                self.syncAll() catch {};
                for (self.ranks) |*rk| rk.w.fitq2_pager.?.drainPrefillColdStage(rk.q) catch {};
            };
            const ktrace_active = self.prof_session != null;
            if (ktrace_active) self.prof_session.?.beginKernelTraceStep();
            errdefer if (ktrace_active) self.prof_session.?.endKernelTraceStep(self.ranks[0].dev_idx, false);
            var next: NextEngram = undefined;
            const pending: ?*NextEngram = if (next_prefetch != null and has_async and self.ranks.len == 4 and
                tokens.len >= 16 and (self.pf_options.early or self.fitq2_pf_detail))
            blk: {
                next = .{ .hint = next_prefetch.?, .current = &has_async };
                break :blk &next;
            } else null;
            errdefer if (pending) |n| {
                if (n.started) self.cancelPrefetchEngram();
            };
            try self.runForwardImpl(kv, tokens, start_pos, null, capture_dspark_taps, false, false, active_buf, async_ptr, true, null, prefix_layers, fitq2_stage, false, pending, steer_ctx, do_cap_resid);
            const pair = self.pair_schedule;
            const timed = pair != null and pair.?.trace;
            // Slots 43 and 44 mark each lane before its host join.
            if (timed) try self.markPhase(@as(usize, 43) + active_buf, 0, true);
            if (has_async) {
                // Paired prefixes retain both banks through the layer loop.
                // Only wait at the actual consumer for each table.
                if (pair == null or !pair.?.overlap) {
                    const begin = if (timed) std.Io.Timestamp.now(self.io, .awake) else undefined;
                    if (async_ptr) |ap| ap.join();
                    if (timed) pair.?.joins[active_buf] = PairSchedule.elapsed(self, begin);
                }
                has_async = false;
            }
            const t_sync0 = if (self.prof_phases or self.prof_prefill) std.Io.Timestamp.now(self.io, .awake) else undefined;
            if (self.ranks.len == 1) {
                try self.device.submitBarrier(rk0.q, &.{}, rk0.sig_ptr);
                if (next_prefetch) |np| {
                    try self.startPrefetchEngram(kv, np, active_buf ^ 1);
                }
                try self.device.waitSignal(rk0.q, rk0.sig_ptr, 60_000_000_000);
            } else {
                if (pending) |n| {
                    if (!n.started) try n.launch(self, kv, active_buf, 0);
                } else if (next_prefetch) |np| {
                    try self.startPrefetchEngram(kv, np, active_buf ^ 1);
                }
                const sync_begin = if (timed) std.Io.Timestamp.now(self.io, .awake) else undefined;
                try self.syncAll();
                if (timed) pair.?.syncs[active_buf] = PairSchedule.elapsed(self, sync_begin);
                if (pending) |n| {
                    const elapsed = n.start.durationTo(std.Io.Timestamp.now(self.io, .awake)).nanoseconds;
                    const live = self.prefetch_eng.matches(n.hint.slot_window orelse kv.window_va, n.hint.start_pos, n.hint.tokens);
                    std.debug.print("[fitq2-pf-launch] pos={d} next={d} layer={d} matched={} until_sync_us={d}\n", .{ start_pos, n.hint.start_pos, n.layer, live, @divTrunc(elapsed, 1000) });
                }
            }
            if (self.prof_phases or self.prof_prefill) {
                self.last_d2h_sync_ms = @as(f64, @floatFromInt(t_sync0.durationTo(std.Io.Timestamp.now(self.io, .awake)).nanoseconds)) / 1.0e6;
            }
            if (ktrace_active) self.prof_session.?.endKernelTraceStep(self.ranks[0].dev_idx, true);
            if (fitq2_stage) {
                for (self.ranks) |*rk| try rk.w.fitq2_pager.?.drainPrefillColdStage(rk.q);
            }
            self.harvestExpertProfile();
            if (do_cap_resid) {
                try self.flushResidCapture(self.io, start_pos + @as(u32, @intCast(tokens.len)));
            }
        }

        if (prefix_layers != null) return 0;
        var next_tok: u32 = 0;
        try rk0.scratch_arena.copyOut(self.device, std.mem.asBytes(&next_tok), .{
            .va = rk0.next_tok_s.va,
            .offset = rk0.next_tok_s.offset,
            .size = 4,
        });
        return next_tok;
    }

    pub const SpanSubChunk = struct {
        start: usize,
        len: usize,
    };

    pub fn computeSpanSubChunkRange(total_tokens: usize, sub_max: usize, idx: usize) SpanSubChunk {
        const start = idx * sub_max;
        if (start >= total_tokens) return .{ .start = total_tokens, .len = 0 };
        return .{ .start = start, .len = @min(sub_max, total_tokens - start) };
    }

    pub fn computeSpanSubChunkRangeBalanced(
        total_tokens: usize,
        sub_max: usize,
        sub_idx: usize,
        min_tail: usize,
    ) SpanSubChunk {
        const n_subs: usize = (total_tokens + sub_max - 1) / sub_max;
        if (n_subs >= 2 and min_tail > 0 and min_tail * 2 <= sub_max) {
            const raw_last = total_tokens - (n_subs - 1) * sub_max;
            if (raw_last < min_tail) {
                const tail_base = (n_subs - 2) * sub_max;
                const pair = sub_max + raw_last;
                const penult_len = (pair + 1) / 2;
                if (sub_idx == n_subs - 2) return .{ .start = tail_base, .len = penult_len };
                if (sub_idx == n_subs - 1) return .{ .start = tail_base + penult_len, .len = pair - penult_len };
            }
        }
        return computeSpanSubChunkRange(total_tokens, sub_max, sub_idx);
    }

    pub const SpanStepResult = struct {
        next_tok: u32,
        tap_start_rel: usize = 0,
        tap_len: usize = 0,
    };

    /// Layer-batched spanned prefill: runs `S` sub-chunks of up to `max_chunk` tokens through
    /// each layer's attention/MLA/indexer/router (Phase A), waits ONCE for that layer's cold
    /// expert bank to arrive over PCIe, then runs all `S` sub-chunks' shared+routed MoE and
    /// FFN combine (Phase B) before releasing the bank. Cuts cold-expert PCIe sweeps by `S`x.
    pub fn forwardSpanStep(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        req_alpha: ?f32,
    ) !u32 {
        return (try self.forwardSpanStepOpts(kv, tokens, start_pos, ngram_opt, req_alpha, false, 0)).next_tok;
    }

    pub fn forwardSpanStepOpts(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        req_alpha: ?f32,
        capture_last_taps: bool,
        min_tail_tokens: usize,
    ) !SpanStepResult {
        const rk0 = &self.ranks[0];
        const sub_max: usize = self.rcfg.max_chunk;
        const span_cap: usize = rk0.span_cap;
        if (span_cap < 2 or tokens.len <= sub_max or tokens.len > sub_max * span_cap) {
            const nt = try self.forwardStepWithPrefetchOpts(kv, tokens, start_pos, ngram_opt, capture_last_taps, null, req_alpha, false);
            return .{ .next_tok = nt, .tap_start_rel = 0, .tap_len = if (capture_last_taps) tokens.len else 0 };
        }
        const n_subs: usize = (tokens.len + sub_max - 1) / sub_max;
        if (n_subs < 2) {
            const nt = try self.forwardStepWithPrefetchOpts(kv, tokens, start_pos, ngram_opt, capture_last_taps, null, req_alpha, false);
            return .{ .next_tok = nt, .tap_start_rel = 0, .tap_len = if (capture_last_taps) tokens.len else 0 };
        }
        try self.reclaimScratchLoan();
        const eff_min_tail: usize = if (capture_last_taps) min_tail_tokens else 0;
        const last_r = computeSpanSubChunkRangeBalanced(tokens.len, sub_max, n_subs - 1, eff_min_tail);

        const mc = &rk0.w.mc;
        const h: usize = mc.hidden_size;
        const hc: usize = @max(mc.hc_count, 4);
        const tk: usize = @max(mc.num_experts_per_tok, 6);
        const layer_count: usize = mc.num_hidden_layers;

        const SavedSpanPtrs = struct {
            res_va: u64,
            gates_va: u64,
            prev_gates_va: u64,
            eids_va: u64,
            eids_offset: usize,
            eids_s: VramSlice,
            eweights_va: u64,
            eweights_s: VramSlice,
        };
        var saved_ptrs: [abi.HIX2_TP_MAX_WORLD]SavedSpanPtrs = undefined;
        for (self.ranks, 0..) |*rk, ri| {
            saved_ptrs[ri] = .{
                .res_va = rk.res_va,
                .gates_va = rk.gates_va,
                .prev_gates_va = rk.prev_gates_va,
                .eids_va = rk.eids_va,
                .eids_offset = rk.eids_offset,
                .eids_s = rk.eids_s,
                .eweights_va = rk.eweights_va,
                .eweights_s = rk.eweights_s,
            };
        }
        defer for (self.ranks, 0..) |*rk, ri| {
            const sp = saved_ptrs[ri];
            rk.res_va = sp.res_va;
            rk.gates_va = sp.gates_va;
            rk.prev_gates_va = sp.prev_gates_va;
            rk.eids_va = sp.eids_va;
            rk.eids_offset = sp.eids_offset;
            rk.eids_s = sp.eids_s;
            rk.eweights_va = sp.eweights_va;
            rk.eweights_s = sp.eweights_s;
        };

        const bindSpanSlot = struct {
            fn bind(ranks: []RankState, si: usize, eids_size: usize, eweights_size: usize) void {
                for (ranks) |*rk| {
                    const res_off: u64 = @intCast(si * rk.span_sub_res_bytes);
                    const gates_off: u64 = @intCast(si * rk.span_sub_gates_bytes);
                    const eids_off: usize = si * rk.span_sub_eids_bytes;
                    const eweights_off: usize = si * rk.span_sub_eweights_bytes;
                    rk.res_va = rk.span_res_va + res_off;
                    rk.gates_va = rk.span_gates_va + gates_off;
                    rk.prev_gates_va = rk.span_prev_gates_va + gates_off;
                    rk.eids_va = rk.span_eids_s.va + @as(u64, eids_off);
                    rk.eids_offset = rk.span_eids_s.offset + eids_off;
                    rk.eids_s = .{ .va = rk.eids_va, .offset = rk.eids_offset, .size = eids_size };
                    rk.eweights_va = rk.span_eweights_s.va + @as(u64, eweights_off);
                    rk.eweights_s = .{ .va = rk.eweights_va, .offset = rk.span_eweights_s.offset + eweights_off, .size = eweights_size };
                }
            }
        }.bind;

        const do_span_prof = (self.prof_phases or self.prof_prefill) and
            !self.is_metal and
            self.device.vtable.readSignalTs != null and
            self.prof_ts_sigs.len >= layer_count * 4 + 2;
        var span_ts_len: usize = 0;
        const spanMark = struct {
            fn mark(r: *Runner, enabled: bool, bucket: u8, n_ts: *usize) !void {
                if (!enabled or n_ts.* >= r.prof_ts_sigs.len) return;
                const slot = n_ts.*;
                try r.device.submitBarrierEx(r.ranks[0].q, &.{}, &r.prof_ts_sigs[slot], .{ .flush_doorbell = false });
                r.prof_ts_buckets[slot] = bucket;
                n_ts.* = slot + 1;
            }
        }.mark;

        const fitq2_stage = if (rk0.w.fitq2_pager) |pager| pager.canUsePrefillDualStage() else false;
        errdefer if (fitq2_stage) {
            self.syncAll() catch {};
            for (self.ranks) |*rk| rk.w.fitq2_pager.?.drainPrefillColdStage(rk.q) catch {};
        };

        self.cancelPrefetchEngram();

        // Upload all span token IDs once and embed each sub-chunk directly into span_res[si].
        for (self.ranks) |*rk| {
            try rk.scratch_arena.copyIn(self.device, .{
                .va = rk.span_ids_s.va,
                .offset = rk.span_ids_s.offset,
                .size = tokens.len * @sizeOf(u32),
            }, std.mem.sliceAsBytes(tokens));
            for (0..n_subs) |si| {
                const sub_r = computeSpanSubChunkRangeBalanced(tokens.len, sub_max, si, eff_min_tail);
                const sub_m: u32 = @intCast(sub_r.len);
                const sub_ids_va = rk.span_ids_s.va + @as(u64, sub_r.start) * @sizeOf(u32);
                const sub_res_va = rk.span_res_va + @as(u64, si * rk.span_sub_res_bytes);
                try self.sub(rk, rk.k.embed_gather, .{ sub_m, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41EmbedArgs{
                    .ids_va = sub_ids_va,
                    .embed_va = rk.w.embed_va,
                    .out_va = sub_res_va,
                    .m_tokens = sub_m,
                    .hidden = @intCast(h),
                    .stream_count = @intCast(hc),
                    .embed_is_bf16 = @intFromBool(rk.w.embed_is_bf16),
                    .out_is_f32 = 1,
                    .pad0 = 0,
                });
            }
        }

        if (fitq2_stage) {
            for (self.ranks) |*rk| try rk.w.fitq2_pager.?.beginPrefillColdStage(0);
        }
        var ep_span_sample_toks: u32 = 0;
        if (self.expert_profile_sampler) |*ep| {
            const sub0_len: u32 = @intCast(@min(tokens.len, sub_max));
            if (ep.shouldSample(sub0_len, false, false)) |phase| {
                ep_span_sample_toks = @min(sub0_len, ExpertProfileSampler.max_sample_tokens);
                ep.pending_valid = true;
                ep.pending_phase = phase;
                ep.pending_tok_sample = ep_span_sample_toks;
            }
        }

        const ktrace_span = self.prof_session != null;
        var ktrace_layer_open = false;
        errdefer if (ktrace_span and ktrace_layer_open) self.prof_session.?.endKernelTraceStep(rk0.dev_idx, false);
        try spanMark(self, do_span_prof, 0xFF, &span_ts_len);

        for (0..layer_count) |li| {
            if (ktrace_span) {
                self.prof_session.?.beginKernelTraceStep();
                ktrace_layer_open = true;
            }
            if (fitq2_stage and li + 1 < layer_count) {
                for (self.ranks) |*rk| try rk.w.fitq2_pager.?.beginPrefillColdStage(li + 1);
            }
            const engram_slot_opt: ?usize = if (!self.rcfg.allow_no_engram)
                if (rk0.w.layers[li].engram) |el| el.slot else null
            else
                null;

            // Phase A: run Engram + attention/MLA/indexer/wo/AR + FFN mHC/router directly in span_* slots (zero-copy).
            const ebuf_count: usize = @max(@as(usize, 2), rk0.engram_buf_count);
            for (0..n_subs) |si| {
                const sub_r = computeSpanSubChunkRangeBalanced(tokens.len, sub_max, si, eff_min_tail);
                const sub_toks = tokens[sub_r.start .. sub_r.start + sub_r.len];
                const sub_pos: u32 = start_pos + @as(u32, @intCast(sub_r.start));
                const ebuf: u3 = @intCast(si % ebuf_count);
                if (engram_slot_opt) |eslot| {
                    // Only drain before wrapping around the host_pinned Engram staging ring.
                    if (si >= ebuf_count) try self.syncAll();
                    try self.prepareEngramSlot(eslot, ebuf, sub_toks, sub_pos, ngram_opt);
                }
                bindSpanSlot(self.ranks, si, sub_r.len * tk * @sizeOf(i32), sub_r.len * tk * @sizeOf(f32));
                const steer_ctx = try self.prepareSteerUniform(@intCast(sub_r.len), req_alpha, true);
                const is_last_sub = (si + 1 == n_subs);
                try self.runForwardCore(
                    kv,
                    sub_toks,
                    sub_pos,
                    null,
                    capture_last_taps and is_last_sub,
                    false,
                    false,
                    ebuf,
                    null,
                    false,
                    null,
                    null,
                    fitq2_stage,
                    false,
                    null,
                    steer_ctx,
                    false,
                    .phase_a,
                    li,
                    li + 1,
                    false,
                    false,
                );
            }
            try spanMark(self, do_span_prof, 0, &span_ts_len);

            // Wait ONCE for layer `li`'s cold-expert bank to arrive over PCIe.
            if (fitq2_stage) {
                for (self.ranks) |*rk| try rk.w.fitq2_pager.?.waitPrefillColdStage(li, rk.q);
            }
            try spanMark(self, do_span_prof, 1, &span_ts_len);

            // Phase B: pre-decode shared_w1/w3/w2 ONCE per layer into disjoint 4 MiB twopass slots,
            // then run shared expert + routed MoE + AR2 + FFN mHC combine directly in span_* slots (zero-copy).
            var shared_predecoded = (tokens.len >= fitq2_twopass.DEFAULT_MIN_M * 2);
            if (shared_predecoded) {
                for (self.ranks) |*rk| {
                    if (!(try self.predecodeSharedFitq2ForLayer(rk, li))) {
                        shared_predecoded = false;
                        break;
                    }
                }
            }
            const prev_predecoded = self.span_shared_predecoded;
            self.span_shared_predecoded = shared_predecoded;
            errdefer self.span_shared_predecoded = prev_predecoded;
            for (0..n_subs) |si| {
                const sub_r = computeSpanSubChunkRangeBalanced(tokens.len, sub_max, si, eff_min_tail);
                const sub_toks = tokens[sub_r.start .. sub_r.start + sub_r.len];
                const sub_pos: u32 = start_pos + @as(u32, @intCast(sub_r.start));
                const is_final_sub = (li + 1 == layer_count and si + 1 == n_subs);
                bindSpanSlot(self.ranks, si, sub_r.len * tk * @sizeOf(i32), sub_r.len * tk * @sizeOf(f32));
                const steer_ctx = try self.prepareSteerUniform(@intCast(sub_r.len), req_alpha, true);
                try self.runForwardCore(
                    kv,
                    sub_toks,
                    sub_pos,
                    null,
                    false,
                    false,
                    false,
                    0,
                    null,
                    false,
                    null,
                    null,
                    fitq2_stage,
                    false,
                    null,
                    steer_ctx,
                    false,
                    .phase_b,
                    li,
                    li + 1,
                    false,
                    is_final_sub,
                );
                if (si == 0 and ep_span_sample_toks > 0) {
                    if (self.expert_profile_sampler) |*ep| {
                        const rk0_ep = &self.ranks[0];
                        const n_bytes: usize = @as(usize, ep_span_sample_toks) * @as(usize, ep.top_k) * @sizeOf(u32);
                        const dst_va = ep.dev_buf.va + @as(u64, li) * ep.layer_stride_elems * @sizeOf(u32);
                        try self.device.submitCopyAsync(rk0_ep.q, dst_va, rk0_ep.eids_va, n_bytes, null);
                    }
                }
            }
            self.span_shared_predecoded = prev_predecoded;
            try spanMark(self, do_span_prof, 2, &span_ts_len);

            // Release layer `li`'s cold-expert bank ONCE after all sub-chunks finish MoE.
            if (fitq2_stage) {
                for (self.ranks) |*rk| try rk.w.fitq2_pager.?.releasePrefillColdStage(li, rk.q);
            }
            if (ktrace_span) {
                if (self.ranks.len == 1) {
                    try self.syncRank(rk0);
                } else {
                    try self.syncAll();
                }
                self.prof_session.?.endKernelTraceStep(rk0.dev_idx, true);
                ktrace_layer_open = false;
            }
        }

        if (self.ranks.len == 1) {
            try self.device.submitBarrier(rk0.q, &.{}, rk0.sig_ptr);
            try self.device.waitSignal(rk0.q, rk0.sig_ptr, 60_000_000_000);
        } else {
            try self.syncAll();
        }
        if (do_span_prof and span_ts_len > 1) {
            var sp_acc: [PROF_BUCKET_COUNT]f64 = @splat(0.0);
            harvestGpuPhaseSignals(self.device, self.prof_ts_sigs[0..span_ts_len], self.prof_ts_buckets[0..span_ts_len], self.prof_sys_freq, &sp_acc);
            std.debug.print(
                "[DSV41-SPAN-PROF tokens={d} n_subs={d} pos={d}] phase_a={d:.2}ms wait_cold={d:.2}ms phase_b={d:.2}ms | sum={d:.2}ms\n",
                .{ tokens.len, n_subs, start_pos, sp_acc[0], sp_acc[1], sp_acc[2], sp_acc[0] + sp_acc[1] + sp_acc[2] },
            );
        }
        if (fitq2_stage) {
            for (self.ranks) |*rk| try rk.w.fitq2_pager.?.drainPrefillColdStage(rk.q);
        }
        self.harvestExpertProfile();

        var next_tok: u32 = 0;
        try rk0.scratch_arena.copyOut(self.device, std.mem.asBytes(&next_tok), .{
            .va = rk0.next_tok_s.va,
            .offset = rk0.next_tok_s.offset,
            .size = 4,
        });
        return .{
            .next_tok = next_tok,
            .tap_start_rel = if (capture_last_taps) last_r.start else 0,
            .tap_len = if (capture_last_taps) last_r.len else 0,
        };
    }

    fn validateJointStorage(slots: []const BatchSlotRef) !void {
        try validateJointBatch(slots);
        for (slots, 0..) |head, i| {
            if (head.verify_rows == 0) continue;
            if (head.ngram == null or head.verify_rows > head.kv.max_verify_tokens or
                head.verify_rows > head.kv.window_cap) return error.InvalidArgs;
            for (slots[0..i]) |prev| if (prev.ngram == head.ngram) return error.InvalidArgs;
        }
    }

    pub fn forwardBatchStep(
        self: *Runner,
        slots: []const BatchSlotRef,
        tokens: []const u32,
        out_greedy: []u32,
        capture_dspark_taps: bool,
    ) !void {
        return self.forwardBatchStepWithAlphas(slots, tokens, out_greedy, capture_dspark_taps, null);
    }

    pub fn forwardBatchStepWithAlphas(
        self: *Runner,
        slots: []const BatchSlotRef,
        tokens: []const u32,
        out_greedy: []u32,
        capture_dspark_taps: bool,
        tok_alphas: ?[]const f32,
    ) !void {
        if (slots.len == 0 or slots.len != tokens.len or out_greedy.len != slots.len or
            slots.len > self.verify_logits_cap or slots.len > self.rcfg.max_chunk or
            (if (tok_alphas) |ta| ta.len != slots.len else false))
        {
            return error.InvalidArgs;
        }
        if (slots.len == 1) {
            if (slots[0].verify_rows != 1) return error.InvalidArgs;
            const a0: ?f32 = if (tok_alphas) |ta| ta[0] else null;
            out_greedy[0] = try self.forwardStepWithPrefetchAlpha(slots[0].kv, tokens[0..1], slots[0].start_pos, slots[0].ngram, capture_dspark_taps, null, a0);
            return;
        }
        if (self.rcfg.enforce_zero_eager_decode and !self.is_metal) {
            return error.EagerDecodeForbidden;
        }
        const steer_ctx = if (tok_alphas) |ta|
            try self.prepareSteerSlices(ta)
        else
            try self.prepareSteerUniform(@intCast(tokens.len), null, true);
        return self.forwardBatchStepWithSteerCtx(slots, tokens, out_greedy, capture_dspark_taps, steer_ctx);
    }

    pub fn forwardBatchStepWithOptAlphas(
        self: *Runner,
        slots: []const BatchSlotRef,
        tokens: []const u32,
        out_greedy: []u32,
        capture_dspark_taps: bool,
        tok_alphas: ?[]const ?f32,
    ) !void {
        if (slots.len == 0 or slots.len != tokens.len or out_greedy.len != slots.len or
            slots.len > self.verify_logits_cap or slots.len > self.rcfg.max_chunk or
            (if (tok_alphas) |ta| ta.len != slots.len else false))
        {
            return error.InvalidArgs;
        }
        if (slots.len == 1) {
            if (slots[0].verify_rows != 1) return error.InvalidArgs;
            const a0: ?f32 = if (tok_alphas) |ta| ta[0] else null;
            out_greedy[0] = try self.forwardStepWithPrefetchAlpha(slots[0].kv, tokens[0..1], slots[0].start_pos, slots[0].ngram, capture_dspark_taps, null, a0);
            return;
        }
        if (self.rcfg.enforce_zero_eager_decode and !self.is_metal) {
            return error.EagerDecodeForbidden;
        }
        const steer_ctx = if (tok_alphas) |ta|
            try self.prepareSteerOptSlices(ta)
        else
            try self.prepareSteerUniform(@intCast(tokens.len), null, true);
        return self.forwardBatchStepWithSteerCtx(slots, tokens, out_greedy, capture_dspark_taps, steer_ctx);
    }

    fn forwardBatchStepWithSteerCtx(
        self: *Runner,
        slots: []const BatchSlotRef,
        tokens: []const u32,
        out_greedy: []u32,
        capture_dspark_taps: bool,
        steer_ctx: SteerStepCtx,
    ) !void {
        const joint = slots[0].verify_rows > 1;
        const was_wide = self.fitq2_joint16;
        self.fitq2_joint16 = joint and slots.len > 8;
        defer self.fitq2_joint16 = was_wide;
        if (joint) {
            if (slots.len > 24 or (slots.len > 8 and self.rcfg.min_verify_logits_cap < slots.len) or !capture_dspark_taps or self.ranks.len != 4 or (util.env.fitq2_preset.active != .off and self.ranks[0].w.quant_mode != .fitq2)) return error.InvalidArgs;
            if (self.rcfg.min_verify_logits_cap < 24) {
                for (slots) |ref| if (ref.verify_rows > 4) return error.InvalidArgs;
            }
            try validateJointStorage(slots);
        } else {
            for (slots) |row| if (row.verify_rows != 1) return error.InvalidArgs;
        }
        if (self.rcfg.enforce_zero_eager_decode and !self.is_metal) {
            return error.EagerDecodeForbidden;
        }
        const rk0 = &self.ranks[0];
        self.cancelPrefetchEngram();
        const do_prof_b = self.prof_phases or self.prof_prefill;
        self.last_step_path = .eager;
        self.last_engram_host_ms = 0.0;
        self.last_d2h_sync_ms = 0.0;
        const can_async_engram = (!rk0.w.has_offloaded_moe and !self.prof_phases and !self.rcfg.allow_no_engram and rk0.w.engram != null and (tokens.len >= 16 or (tokens.len >= 2 and self.ranks.len == 1)));
        var has_async = false;
        var async_ptr: ?*AsyncEngramState = null;
        defer if (has_async) if (async_ptr) |ap| ap.waitIdle();
        const t_eng_b = if (do_prof_b) std.Io.Timestamp.now(self.io, .awake) else undefined;
        if (can_async_engram) {
            has_async = try self.startEngramAsync(tokens, 0, null, slots, 0, &self.engram_async_slots[0]);
            if (has_async) async_ptr = &self.engram_async_slots[0];
        } else {
            try self.prepareEngram(tokens, 0, null, slots);
        }
        if (do_prof_b) {
            self.last_engram_host_ms = @as(f64, @floatFromInt(t_eng_b.durationTo(std.Io.Timestamp.now(self.io, .awake)).nanoseconds)) / 1.0e6;
        }
        if (joint) {
            for (slots) |row| {
                if (row.verify_rows > 0) try self.saveVerifyBackup(row.kv, row.start_pos, row.verify_rows);
            }
        }
        for (self.ranks) |*rk| {
            try rk.scratch_arena.copyIn(self.device, rk.ids_s, std.mem.sliceAsBytes(tokens));
        }
        const ktrace_active = self.prof_session != null;
        var ktrace_harvested = false;
        if (ktrace_active) self.prof_session.?.beginKernelTraceStep();
        errdefer if (ktrace_active and !ktrace_harvested) self.prof_session.?.endKernelTraceStep(rk0.dev_idx, false);
        try self.runForwardImpl(slots[0].kv, tokens, 0, null, capture_dspark_taps, true, joint, 0, async_ptr, true, slots, null, false, false, null, steer_ctx, false);
        if (has_async) {
            if (async_ptr) |ap| ap.waitIdle();
            has_async = false;
        }
        const t_sync_b = if (do_prof_b) std.Io.Timestamp.now(self.io, .awake) else undefined;
        if (self.ranks.len == 1) {
            try self.syncRank(rk0);
        } else {
            try self.syncAll();
        }
        const t_sync_b_done = if (do_prof_b) std.Io.Timestamp.now(self.io, .awake) else undefined;
        if (ktrace_active) {
            self.prof_session.?.endKernelTraceStep(rk0.dev_idx, true);
            ktrace_harvested = true;
        }
        self.harvestExpertProfile();
        const t_copy_b0 = if (do_prof_b) std.Io.Timestamp.now(self.io, .awake) else undefined;
        try rk0.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(out_greedy), .{
            .va = rk0.next_tok_s.va,
            .offset = rk0.next_tok_s.offset,
            .size = tokens.len * 4,
        });
        if (do_prof_b) {
            const sync_ns = t_sync_b.durationTo(t_sync_b_done).nanoseconds;
            const copy_ns = t_copy_b0.durationTo(std.Io.Timestamp.now(self.io, .awake)).nanoseconds;
            self.last_d2h_sync_ms = @as(f64, @floatFromInt(sync_ns + copy_ns)) / 1.0e6;
        }
    }

    pub fn forwardVerifyStep(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        out_logits_rows: ?[]f32,
        out_argmax: []u32,
    ) !void {
        return self.forwardVerifyStepWithAlpha(kv, tokens, start_pos, ngram_opt, out_logits_rows, out_argmax, null);
    }

    // Diagnostic for width-dependent rounding in the native FP16 attention
    // reduction. Only use the six-row schedule inside a solo verify call.
    fn soloMlaSplit(requested: bool, cus: u32, heads: u32, rows: u32, keys: u32, max_split: u32, normal: u32) u32 {
        const scratch_rows = @max(@as(usize, 8), mtp_mod.MAX_DRAFT_BLOCK + 1);
        if (!requested or rows < 7 or rows > 9 or rows > scratch_rows or heads != 16 or keys != 512 or max_split <= 1) return normal;
        return selectMlaSplitK(cus, heads, 6, keys, max_split);
    }

    fn orderedSolo(enabled: bool, rows: usize, joint: bool, ring: bool, supported_kv: bool) bool {
        return enabled and rows >= 2 and rows <= 8 and !joint and !ring and supported_kv;
    }

    test "FITQ2 ordered solo verification excludes joint, ring and unsupported KV modes" {
        const expect = std.testing.expect;
        for (0..25) |rows| {
            try expect(orderedSolo(true, rows, false, false, true) == (rows >= 2 and rows <= 8));
            try expect(!orderedSolo(false, rows, false, false, true));
            try expect(!orderedSolo(true, rows, true, false, true));
            try expect(!orderedSolo(true, rows, false, true, true));
            try expect(!orderedSolo(true, rows, false, false, false));
        }
    }

    fn allowSoloNine(requested: bool, tp: usize, rows: usize, cap: usize, active: bool) bool {
        return requested and tp == 4 and rows == 9 and cap == 24 and active;
    }

    pub fn forwardVerifyStepWithAlpha(
        self: *Runner,
        kv: *KvState,
        tokens: []const u32,
        start_pos: u32,
        ngram_opt: ?*engram_mod.NgramHashState,
        out_logits_rows: ?[]f32,
        out_argmax: []u32,
        req_alpha: ?f32,
    ) !void {
        const rk0 = &self.ranks[0];
        if (tokens.len == 0 or tokens.len > self.verify_logits_cap or tokens.len > self.rcfg.max_chunk) return error.InvalidArgs;
        if (out_argmax.len != tokens.len) return error.LengthMismatch;
        if (out_logits_rows) |lr| {
            if (lr.len != tokens.len * rk0.w.mc.vocab_size) return error.LengthMismatch;
        }
        // Experimental single-sequence verification only. Preserve the existing
        // KV and rollback semantics and restore the flags on every exit.
        const prev_wide = self.fitq2_joint16;
        defer self.fitq2_joint16 = prev_wide;
        const previous_solo = self.fitq2_solo9;
        defer self.fitq2_solo9 = previous_solo;
        self.fitq2_solo9 = tokens.len == 9 and !prev_wide and kv.kv_mode == .fp16 and !kv.kv_ring_active and allowSoloNine(
            util.env.parseBoolTrue(util.env.getSlice(util.env.Names.ds41_fitq2_solo9) orelse "0"),
            self.ranks.len,
            tokens.len,
            self.rcfg.min_verify_logits_cap,
            rk0.w.quant_mode == .fitq2 and rk0.w.mc.num_experts_per_tok == 6 and !self.is_metal and
                self.fitq2_grid24 and self.fitq2_tile_verify and self.fitq2_stage_min_uses == 1 and
                self.fitq2_adaptive_loan and !self.fitq2_frequency and !self.fitq2_resident_first and
                tokens.len <= kv.max_verify_tokens and tokens.len <= kv.window_cap and
                self.device.gfxTarget(rk0.dev_idx) == hal.parseGfxTarget("gfx1030"),
        );
        if (self.fitq2_solo9) self.fitq2_joint16 = true;
        // Keep the reduction order local to this verification call.
        // Restore both options even if a dispatch fails part-way through.
        const prior_order = self.fitq2_ordered_verify;
        const prior_gate = self.fitq2_gate_norm;
        defer self.fitq2_ordered_verify = prior_order;
        defer self.fitq2_gate_norm = prior_gate;
        self.fitq2_ordered_verify = orderedSolo(self.fitq2_greedy_order, tokens.len, prev_wide, kv.kv_ring_active, kv.kv_mode == .fp16 or kv.kv_mode == .hi2_8b);
        if (self.fitq2_ordered_verify) self.fitq2_gate_norm = false;
        const previous_split = self.fitq2_reference_split;
        defer self.fitq2_reference_split = previous_split;
        self.fitq2_reference_split = tokens.len >= 7 and tokens.len <= 9 and !prev_wide and
            self.ranks.len == 4 and !self.is_metal and rk0.w.quant_mode == .fitq2 and
            kv.kv_mode == .fp16 and !kv.kv_ring_active and self.device.gfxTarget(rk0.dev_idx) == hal.parseGfxTarget("gfx1030") and
            (self.fitq2_solo9 or self.d7_prompt != 0 or util.env.parseBoolTrue(util.env.getSlice(util.env.Names.ds41_fitq2_reference_split) orelse "0"));
        self.cancelPrefetchEngram();
        const use_graph = (!self.prof_phases and self.expert_profile_sampler == null and !rk0.w.has_offloaded_moe and (rk0.w.expert_pager == null) and rk0.dense_fitq2 == null and rk0.fitq2_decode_stage == null and start_pos >= 2 and tokens.len <= mtp_mod.MAX_DRAFT_BLOCK + 1 and tokens.len <= kv.window_cap);
        const can_async_engram_v = (use_graph and self.ranks.len == 1 and !self.rcfg.allow_no_engram and rk0.w.engram != null);
        var has_async = false;
        var async_ptr: ?*AsyncEngramState = null;
        defer if (has_async) if (async_ptr) |ap| ap.join();
        if (can_async_engram_v) {
            has_async = try self.startEngramAsync(tokens, start_pos, ngram_opt, null, 0, &self.engram_async_slots[0]);
            if (has_async) async_ptr = &self.engram_async_slots[0];
        } else {
            try self.prepareEngram(tokens, start_pos, ngram_opt, null);
        }
        if (self.rcfg.enforce_zero_eager_decode and self.expert_profile_sampler == null and !self.is_metal and !use_graph and
            start_pos >= 2 and tokens.len <= mtp_mod.MAX_DRAFT_BLOCK + 1 and tokens.len <= kv.window_cap and
            !(self.isMegaEnabled(kv) and tokens.len <= 8))
        {
            return error.EagerDecodeForbidden;
        }
        try self.saveVerifyBackup(kv, start_pos, @intCast(tokens.len));
        for (self.ranks) |*rk| {
            try rk.scratch_arena.copyIn(self.device, rk.ids_s, std.mem.sliceAsBytes(tokens));
        }
        const graph_taps = (self.dspark_taps_va != 0);
        if (self.isMegaEnabled(kv) and tokens.len <= 8) {
            if (has_async) {
                if (async_ptr) |ap| ap.join();
                has_async = false;
                async_ptr = null;
            }
            const ktrace_mv = self.prof_session != null;
            var ktrace_mv_done = false;
            if (ktrace_mv) self.prof_session.?.beginKernelTraceStep();
            errdefer if (ktrace_mv and !ktrace_mv_done) self.prof_session.?.endKernelTraceStep(rk0.dev_idx, false);
            const mv_ok = try self.tryRunMegaVerify(kv, tokens, start_pos, out_logits_rows != null, 0, true, out_argmax);
            if (ktrace_mv) {
                self.prof_session.?.endKernelTraceStep(rk0.dev_idx, mv_ok);
                ktrace_mv_done = true;
            }
            if (mv_ok) {
                if (out_logits_rows) |lr| {
                    const vocab_sz: usize = rk0.w.mc.vocab_size;
                    if (self.ranks.len > 1 and rk0.w.tp_plan.head_sharded) {
                        for (self.ranks) |*rk| {
                            const off: usize = rk.w.tp_plan.head_vocab_offset;
                            const v_loc: usize = rk.w.tp_plan.head_vocab_local;
                            for (0..tokens.len) |ti| {
                                try rk.scratch_arena.copyOut(
                                    self.device,
                                    std.mem.sliceAsBytes(lr[ti * vocab_sz + off .. ti * vocab_sz + off + v_loc]),
                                    .{
                                        .va = rk.logits_s.va + ti * v_loc * 4,
                                        .offset = rk.logits_s.offset + ti * v_loc * 4,
                                        .size = v_loc * 4,
                                    },
                                );
                            }
                        }
                    } else {
                        try rk0.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(lr), .{
                            .va = rk0.logits_s.va,
                            .offset = rk0.logits_s.offset,
                            .size = lr.len * 4,
                        });
                    }
                }
                return;
            }
        }
        const steer_ctx = try self.prepareSteerUniform(@intCast(tokens.len), req_alpha, !use_graph);
        if (use_graph) {
            const vgs = self.getOrInitKvVerifyGraphSet(kv);
            const dg = &vgs.by_m[tokens.len][start_pos & 1];
            if (dg.n_ranks == 0) {
                var cap_ranks: usize = 0;
                errdefer {
                    for (0..cap_ranks) |ri| {
                        self.device.endGraphCapture(self.ranks[ri].q) catch {};
                    }
                    dg.deinit(self.allocator);
                }
                const seg0_bytes: usize = if (self.ranks.len == 1 and has_async) 256 * 1024 else 512 * 1024;
                for (self.ranks, 0..) |*rk, ri| {
                    dg.ranks[ri].segs[0] = try aql_graph.AqlGraph.init(self.allocator, self.device, rk.dev_idx, seg0_bytes);
                    dg.n_ranks += 1;
                    try self.device.beginGraphCapture(rk.q, &(dg.ranks[ri].segs[0].?));
                    cap_ranks += 1;
                }
                try self.runForwardImpl(kv, tokens, start_pos, dg, graph_taps, true, true, 0, null, !can_async_engram_v, null, null, false, false, null, steer_ctx, false);
                for (0..cap_ranks) |ri| {
                    try self.device.endGraphCapture(self.ranks[ri].q);
                }
                cap_ranks = 0;
            } else {
                for (0..self.ranks.len) |ri| {
                    patchDecodeGraphRank(&dg.ranks[ri], &self.ranks[ri], &kv.ranks[ri], start_pos, &rk0.w.mc);
                }
                self.patchDecodeGraphSteer(dg, start_pos, steer_ctx);
                try self.prepareRingResolveForReplay(dg, kv, start_pos);
            }
            const ktrace_vg = self.prof_session != null;
            var ktrace_vg_done = false;
            if (ktrace_vg) self.prof_session.?.beginKernelTraceStep();
            errdefer if (ktrace_vg and !ktrace_vg_done) self.prof_session.?.endKernelTraceStep(rk0.dev_idx, false);
            if (self.ranks.len == 1) {
                try self.replaySegmentedGraphRank(rk0, &dg.ranks[0], async_ptr);
                if (has_async) {
                    if (async_ptr) |ap| ap.join();
                    has_async = false;
                }
            } else {
                var g_ptrs: [abi.HIX2_TP_MAX_WORLD]*const aql_graph.AqlGraph = undefined;
                for (0..self.ranks.len) |ri| g_ptrs[ri] = &(dg.ranks[ri].segs[0].?);
                try aql_graph.validateMultiRankGraphsNonEmpty(g_ptrs[0..self.ranks.len], self.rcfg.enforce_zero_eager_decode);
                for (self.ranks, 0..) |*rk, ri| {
                    try self.device.replayGraph(rk.q, g_ptrs[ri], rk.sig_ptr);
                    self.device.flushQueue(rk.q);
                }
                for (self.ranks) |*rk| {
                    try self.device.waitSignal(rk.q, rk.sig_ptr, 60_000_000_000);
                }
                if (self.tp_group) |*tp| try tp.checkAbort();
            }
            if (ktrace_vg) {
                self.prof_session.?.endKernelTraceStep(rk0.dev_idx, true);
                ktrace_vg_done = true;
            }
        } else {
            if (self.rcfg.enforce_zero_eager_decode and self.expert_profile_sampler == null and !self.is_metal and start_pos >= 2 and tokens.len <= mtp_mod.MAX_DRAFT_BLOCK + 1 and tokens.len <= kv.window_cap) {
                return error.EagerDecodeForbidden;
            }
            const ktrace_ve = self.prof_session != null;
            var ktrace_ve_done = false;
            if (ktrace_ve) self.prof_session.?.beginKernelTraceStep();
            errdefer if (ktrace_ve and !ktrace_ve_done) self.prof_session.?.endKernelTraceStep(rk0.dev_idx, false);
            try self.runForwardImpl(kv, tokens, start_pos, null, graph_taps, true, true, 0, async_ptr, true, null, null, false, false, null, steer_ctx, false);
            if (self.ranks.len == 1) {
                try self.syncRank(rk0);
            } else {
                try self.syncAll();
            }
            if (ktrace_ve) {
                self.prof_session.?.endKernelTraceStep(rk0.dev_idx, true);
                ktrace_ve_done = true;
            }
            self.harvestExpertProfile();
        }
        try rk0.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(out_argmax), .{
            .va = rk0.next_tok_s.va,
            .offset = rk0.next_tok_s.offset,
            .size = tokens.len * 4,
        });
        if (out_logits_rows) |lr| {
            const vocab_sz: usize = rk0.w.mc.vocab_size;
            if (self.ranks.len > 1 and rk0.w.tp_plan.head_sharded) {
                for (self.ranks) |*rk| {
                    const off: usize = rk.w.tp_plan.head_vocab_offset;
                    const v_loc: usize = rk.w.tp_plan.head_vocab_local;
                    for (0..tokens.len) |ti| {
                        try rk.scratch_arena.copyOut(
                            self.device,
                            std.mem.sliceAsBytes(lr[ti * vocab_sz + off .. ti * vocab_sz + off + v_loc]),
                            .{
                                .va = rk.logits_s.va + ti * v_loc * 4,
                                .offset = rk.logits_s.offset + ti * v_loc * 4,
                                .size = v_loc * 4,
                            },
                        );
                    }
                }
            } else {
                try rk0.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(lr), .{
                    .va = rk0.logits_s.va,
                    .offset = rk0.logits_s.offset,
                    .size = tokens.len * vocab_sz * 4,
                });
            }
        }
    }

    pub fn readLogitRow(self: *const Runner, row_idx: usize, out_logits: []f32) !void {
        const rk0 = &self.ranks[0];
        const vocab_sz: usize = rk0.w.mc.vocab_size;
        if (out_logits.len != vocab_sz) return error.LengthMismatch;
        if (row_idx >= self.verify_logits_cap) return error.InvalidArgs;
        if (self.ranks.len > 1 and rk0.w.tp_plan.head_sharded) {
            for (self.ranks) |*rk| {
                const off: usize = rk.w.tp_plan.head_vocab_offset;
                const v_loc: usize = rk.w.tp_plan.head_vocab_local;
                try rk.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(out_logits[off .. off + v_loc]), .{
                    .va = rk.logits_s.va + row_idx * v_loc * 4,
                    .offset = rk.logits_s.offset + row_idx * v_loc * 4,
                    .size = v_loc * 4,
                });
            }
        } else {
            try rk0.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(out_logits), .{
                .va = rk0.logits_s.va + row_idx * vocab_sz * 4,
                .offset = rk0.logits_s.offset + row_idx * vocab_sz * 4,
                .size = vocab_sz * 4,
            });
        }
    }

    /// Reads the `f32` logits vector from the last single-output `forwardStep` call (length = `mc.vocab_size`).
    pub fn readLastLogits(self: *const Runner, out_logits: []f32) !void {
        return self.readLogitRow(0, out_logits);
    }
};

test "deepseek41 validateEngramSupport validates Engram geometry cleanly" {
    var mc = model_config.ModelConfig{};
    mc.engram_layer_mask = 0;
    try validateEngramSupport(&mc, false);
    try validateEngramSupport(&mc, true);

    mc.engram_layer_mask = ds41_cfg.DeepSeek41Defaults.engram_layer_mask;
    mc.engram_max_ngram_size = 4;
    mc.engram_n_heads = 8;
    mc.engram_head_dim = 256;
    try validateEngramSupport(&mc, false);
    try validateEngramSupport(&mc, true);
    mc.engram_head_dim = 17;
    try std.testing.expectError(error.UnsupportedEngramLayers, validateEngramSupport(&mc, false));
    try validateEngramSupport(&mc, true);

    mc.engram_layer_mask = 0;
    mc.num_hidden_layers = 4;
    mc.quant_format = .mxfp4_mxfp8;
    try validateRunnerConfig(&mc, true);
    try validateRunnerConfigEx(&mc, true, .kfd_aql);
    mc.quant_format = .mxfp4;
    try validateRunnerConfig(&mc, true);
    try validateRunnerConfigEx(&mc, true, .kfd_aql);
    mc.quant_format = .mxfp8;
    try validateRunnerConfig(&mc, true);
    mc.quant_format = .none;
    try std.testing.expectError(error.UnsupportedQuantMethod, validateRunnerConfig(&mc, true));
    try std.testing.expectError(error.UnsupportedQuantMethod, validateRunnerConfigEx(&mc, true, .kfd_aql));

    mc.quant_format = .hi2_v6_1;
    mc.n_routed_experts = 513;
    try std.testing.expectError(error.UnsupportedModelDimensions, validateRunnerConfig(&mc, true));

    mc.n_routed_experts = 384;
    mc.kv_source_layer_ids_len = 1;
    mc.kv_source_layer_ids[0] = 2;
    mc.compress_ratios_len = 4;
    mc.compress_ratios = @splat(0);
    mc.compress_ratios[2] = 4;
    try std.testing.expectError(error.UnsupportedModelDimensions, validateRunnerConfig(&mc, true));

    mc.compress_ratios[2] = 2;
    try validateRunnerConfig(&mc, true);
    try validateRunnerConfigEx(&mc, true, .kfd_aql);

    mc.intermediate_size = 1024;
    mc.shared_expert_intermediate_size = 0;
    try std.testing.expectEqual(@as(u32, 1024), Runner.sharedInterDim(&mc));
    const base_scratch = Runner.estimateScratchBytes(&mc, .{ .max_seq_len = 4096, .max_chunk = 16 });
    mc.shared_expert_intermediate_size = 8192;
    try std.testing.expectEqual(@as(u32, 8192), Runner.sharedInterDim(&mc));
    const sh8_scratch = Runner.estimateScratchBytes(&mc, .{ .max_seq_len = 4096, .max_chunk = 16 });
    try std.testing.expect(sh8_scratch > base_scratch);
    mc.shared_expert_intermediate_size = 16384;
    const sh16_scratch = Runner.estimateScratchBytes(&mc, .{ .max_seq_len = 4096, .max_chunk = 16, .nax_row_chunk = 5120 });
    try std.testing.expect(sh16_scratch - sh8_scratch >= 8192 * 5120);

    // Wave A: TP-local / mode-aware scratch & compressed KV cand_s decoupling.
    mc.hidden_size = 5120;
    mc.num_attention_heads = 64;
    mc.head_dim = 512;
    mc.q_lora_rank = 1536;
    mc.o_lora_rank = 512;
    mc.intermediate_size = 2304;
    mc.shared_expert_intermediate_size = 2304;
    mc.n_routed_experts = 384;
    mc.kv_source_layer_ids_len = 1;
    mc.kv_source_layer_ids[0] = 3;
    mc.vocab_size = 129_280;
    mc.engram_n_heads = 8;
    mc.engram_head_dim = 256;
    mc.engram_max_ngram_size = 4;
    mc.dspark_target_layer_ids_len = 3;
    const rcfg262 = RunnerConfig{ .max_seq_len = 262_144, .max_chunk = 2048 };
    const kv_slot = KvState.estimateBytes(&mc, rcfg262);
    try std.testing.expect(kv_slot < 400 * 1024 * 1024);
    mc.quant_format = .mxfp4_mxfp8;
    const rdna_mxfp_tp8 = Runner.estimateScratchBytesEx(&mc, rcfg262, 8, 1, false, false, false, .mxfp4_mxfp8);
    mc.quant_format = .hi2_v6_1;
    const rdna_hi2_tp8 = Runner.estimateScratchBytesEx(&mc, rcfg262, 8, 0, false, false, false, .hi2_v6);
    const metal_hi2_tp1 = Runner.estimateScratchBytesEx(&mc, rcfg262, 1, 0, true, true, true, .hi2_v6);
    try std.testing.expect(rdna_hi2_tp8 + 450 * 1024 * 1024 < metal_hi2_tp1);
    try std.testing.expect(rdna_mxfp_tp8 + 600 * 1024 * 1024 < metal_hi2_tp1);
}

test "deepseek41 DecodeParityGraph deinit resets graph and patches for slot reuse" {
    const allocator = std.testing.allocator;
    var pg = DecodeParityGraph{};
    try pg.ranks[0].patches.append(allocator, .{ .ka_off = 4, .kind = .rope_pos });
    pg.n_ranks = 1;
    pg.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), pg.n_ranks);
    try std.testing.expect(pg.ranks[0].segs[0] == null);
    try std.testing.expectEqual(@as(u8, 0), pg.ranks[0].seg_count);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0 }, &pg.ranks[0].seg_slot_masks);
    try std.testing.expectEqual(@as(usize, 0), pg.ranks[0].patches.items.len);
    try pg.ranks[0].patches.append(allocator, .{ .ka_off = 8, .kind = .idx_score_nax, .m_tokens = 6, .seg_idx = 2 });
    pg.n_ranks = 1;
    pg.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), pg.ranks[0].patches.items.len);
    const pf = PrefetchEngramState{ .active = true, .kv_window_va = 0x1000, .start_pos = 4096, .m_tokens = 3, .first_tok = 11, .last_tok = 33, .buf_idx = 1 };
    try std.testing.expect(pf.matches(0x1000, 4096, &.{ 11, 22, 33 }));
    try std.testing.expect(!pf.matches(0x2000, 4096, &.{ 11, 22, 33 }));
    try std.testing.expect(!pf.matches(0x1000, 4096, &.{ 11, 22, 99 }));
}

test "deepseek41 recordPatch and patchDecodeGraph update AQL packets without fallback_ops" {
    const alloc = std.testing.allocator;
    var ka_buf: [256]u8 = @splat(0);
    var pkt: aql_graph.RawAqlPacket = @splat(0);
    std.mem.writeInt(u16, pkt[4..6], 64, .little); // workgroup_size_x = 64

    var dg = RankDecodeGraph{
        .segs = .{
            aql_graph.AqlGraph{
                .allocator = alloc,
                .device = undefined,
                .dev_idx = 0,
                .kernarg_buf = .{
                    .va = 0,
                    .size = ka_buf.len,
                    .handle = 0,
                    .host_ptr = &ka_buf,
                    .kind = .host_pinned,
                    .dev_idx = 0,
                },
                .kernarg_cap = ka_buf.len,
                .last_ka_off = 64,
            },
            null,
            null,
        },
        .seg_count = 1,
    };
    defer {
        dg.segs[0].?.packets.deinit(alloc);
        dg.patches.deinit(alloc);
    }
    try dg.segs[0].?.packets.append(alloc, pkt);
    try Runner.recordPatch(&dg.patches, &dg.segs[0], .{ .ka_off = 0, .kind = .idx_score, .ratio = 2 });
    try std.testing.expectEqual(@as(u32, 0), dg.patches.items[0].op_idx);

    var kv: KvState = undefined;
    kv.ranks[0].main_kv_vas = @splat(0);
    kv.ranks[0].index_k_vas = @splat(0);
    kv.ranks[0].main_kv_is_i8 = false;
    const rk_dummy: RankState = .{ .comp_kv_stage_va = 0, .rank = 0, .dev_idx = 0, .is_rdna2 = true, .is_rdna3 = false, .owns_q = false, .q = undefined, .sig = undefined, .owns_sig = false, .sig_ptr = undefined, .w = undefined, .k = undefined, .scratch_arena = undefined, .ids_s = undefined, .res_va = 0, .gates_va = 0, .prev_gates_va = 0, .mhc_part_va = 0, .router_sc_va = 0, .router_ch_va = 0, .layer_in_va = 0, .norm_out_va = 0, .x_i8_va = 0, .x_sc_va = 0, .x_i8_alt_va = 0, .x_sc_alt_va = 0, .w_i8_pf_va = 0, .qr_va = 0, .q_va = 0, .kv_va = 0, .q_idx_va = 0, .w_idx_va = 0, .scores_va = 0, .cand_mask_va = 0, .selected_slots = @splat(0), .o_va = 0, .mla_part_o_va = 0, .mla_part_lse_va = 0, .grouped_va = 0, .delta_va = 0, .comp_kv_tmp_va = 0, .comp_gate_tmp_va = 0, .eids_s = undefined, .eweights_s = undefined, .eids_offset = 0, .eids_va = 0, .eweights_va = 0, .moe_act_eids_va = 0, .moe_act_offs_va = 0, .moe_sorted_pairs_va = 0, .moe_num_pad_va = 0, .moe_chunks_va = 0, .moe_slot_map_s = undefined, .moe_sorted_ids_va = 0, .moe_expert_ids_va = 0, .moe_n_pad_va = 0, .moe_cta_info_va = 0, .moe_n_cta_va = 0, .moe_groups_va = 0, .moe_num_uniq_va = 0, .gate_buf_va = 0, .up_buf_va = 0, .routed_out_va = 0, .shared_out_va = 0, .hidden_last_va = 0, .logits_s = undefined, .argmax_val_s = undefined, .next_tok_s = undefined };
    const mc = model_config.ModelConfig{};
    Runner.patchDecodeGraphRank(&dg, &rk_dummy, &kv.ranks[0], 129, &mc);

    const patched_pkt = dg.segs[0].?.packets.items[0];
    try std.testing.expectEqual(@as(u32, 65 * 64), std.mem.readInt(u32, patched_pkt[12..16], .little));
    const kv_len_off = 64 + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "kv_len");
    const stride_off = 64 + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "max_kv_stride");
    const pos_off = 64 + @offsetOf(abi.Hix2Ds41IndexerScoreArgs, "start_pos");
    try std.testing.expectEqual(@as(u32, 65), std.mem.readInt(u32, ka_buf[kv_len_off..][0..4], .little));
    try std.testing.expectEqual(@as(u32, 65), std.mem.readInt(u32, ka_buf[stride_off..][0..4], .little));
    try std.testing.expectEqual(@as(u32, 129), std.mem.readInt(u32, ka_buf[pos_off..][0..4], .little));

    // Also verify wg_x == 256 (indexer_score_b8) patches grid_x = ceil(max_c_rows / 8).
    std.mem.writeInt(u16, dg.segs[0].?.packets.items[0][4..6], 256, .little);
    Runner.patchDecodeGraphRank(&dg, &rk_dummy, &kv.ranks[0], 129, &mc);
    try std.testing.expectEqual(@as(u32, 9 * 256), std.mem.readInt(u32, dg.segs[0].?.packets.items[0][12..16], .little));
}

test "deepseek41 KvState ring-backed arena sizing avoids double-reserving full main KV" {
    const mc = ds41_cfg.defaultModelConfig();
    const spec = arch_spec.specFor(.gfx1030);
    const full = KvState.estimateBytesForArch(&mc, .{
        .max_seq_len = 262_144,
        .kv_resident_tokens = 0,
    }, spec, .kfd_aql);
    const ring_split = KvState.estimateSplitForArch(&mc, .{
        .max_seq_len = 262_144,
        .kv_resident_tokens = 32_768,
    }, spec, .kfd_aql);
    const ring_total = KvState.estimateBytesForArch(&mc, .{
        .max_seq_len = 262_144,
        .kv_resident_tokens = 32_768,
    }, spec, .kfd_aql);
    try std.testing.expectEqual(ring_split.arena_bytes + ring_split.ring_bytes, ring_total);
    try std.testing.expect(ring_split.ring_bytes > 0);
    try std.testing.expect(ring_split.arena_bytes < full);
    try std.testing.expect(ring_total < full);
}

test "deepseek41 KvState Metal estimate includes extra int8 and topk workspace" {
    const mc = ds41_cfg.defaultModelConfig();
    const spec = arch_spec.specFor(.gfx1030);
    const rcfg: RunnerConfig = .{ .max_seq_len = 262_144, .kv_resident_tokens = 0 };
    const metal_arena = KvState.estimateArenaBytesForArch(&mc, rcfg, spec, .metal);
    const metal_total = KvState.estimateBytesForArch(&mc, rcfg, spec, .metal);
    try std.testing.expectEqual(metal_arena, metal_total);
    try std.testing.expect(metal_arena > KvState.estimateMetalExtraBytes(&mc, rcfg));
}

test "deepseek41 ringSubBatchTokens partitions prefill batches exceeding n_ring_slots" {
    // Union of 10 tokens * 512 selected keys = 5120 > 2048 ring slots -> sub_m = 4 (4, 4, 2).
    const sub_m = try KvState.ringSubBatchTokens(2048, 512, 10);
    try std.testing.expectEqual(@as(u32, 4), sub_m);
    var off: u32 = 0;
    var batches: usize = 0;
    while (off < 10) {
        const cur = @min(sub_m, 10 - off);
        try std.testing.expect(@as(usize, cur) * 512 <= 2048);
        off += cur;
        batches += 1;
    }
    try std.testing.expectEqual(@as(usize, 3), batches);
    try std.testing.expectEqual(@as(u32, 10), off);
    // Single token exceeding n_ring_slots returns KvRingTooSmall instead of dropping keys.
    try std.testing.expectError(error.KvRingTooSmall, KvState.ringSubBatchTokens(256, 512, 4));
    // When n_host_blocks < idx_topk, cap selected-key bound to available host rows & causal rows.
    const capped_host = KvState.ringPerTokKeyBound(256, 400, 512, true);
    try std.testing.expectEqual(@as(usize, 256), capped_host);
    try std.testing.expectEqual(@as(u32, 1), try KvState.ringSubBatchTokens(256, capped_host, 4));
    const capped_causal = KvState.ringPerTokKeyBound(1024, 64, 512, true);
    try std.testing.expectEqual(@as(usize, 64), capped_causal);
    try std.testing.expectEqual(@as(u32, 4), try KvState.ringSubBatchTokens(256, capped_causal, 8));
}

test "validateJointBatch checks contiguous segments and rejects aliased kv" {
    var kv: [4]KvState = undefined;
    var ng: [4]engram_mod.NgramHashState = undefined;
    var rows4: [16]BatchSlotRef = undefined;
    for (0..4) |i| {
        for (0..4) |j| {
            rows4[i * 4 + j] = .{ .kv = &kv[i], .ngram = &ng[i], .verify_rows = if (j == 0) 4 else 0, .start_pos = @intCast(128 + i * 65 + j) };
        }
    }
    try validateJointBatch(&rows4);
    var rows24: [24]BatchSlotRef = undefined;
    for (0..4) |i| {
        for (0..6) |j| {
            rows24[i * 6 + j] = .{ .kv = &kv[i], .ngram = &ng[i], .verify_rows = if (j == 0) 6 else 0, .start_pos = @intCast(256 + i * 65 + j) };
        }
    }
    try validateJointBatch(&rows24);
    rows4[5].start_pos += 1;
    try std.testing.expectError(error.InvalidArgs, validateJointBatch(&rows4));
    rows4[5].start_pos -= 1;
    rows4[4].kv = &kv[0];
    try std.testing.expectError(error.InvalidArgs, validateJointBatch(&rows4));
}

test "deepseek41 buildMegaRankConfig wires per-rank dspark_taps_va and LAY_DSPARK_TAP on rank 7" {
    const allocator = std.testing.allocator;
    const MockGpu = struct {
        fn deinit(_: *anyopaque) void {}
        fn initDevs(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return error.InvalidGpu;
        }
        fn allocMem(_: *anyopaque, _: u32, _: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
            return error.InvalidGpu;
        }
        fn importDma(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.InvalidGpu;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn peer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            return error.InvalidGpu;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.InvalidGpu;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.InvalidGpu;
        }
        fn createQ(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.InvalidGpu;
        }
        fn destroyQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submit(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn flushQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn barrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn waitSig(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSig(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn copyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn copyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {}
        fn allocSig(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.InvalidGpu;
        }
        fn freeSig(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simd(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfx(_: *anyopaque, _: u32) u32 {
            return 1030;
        }
        fn info(_: *anyopaque, dev: u32) hal.GpuInfo {
            return .{ .dev_idx = dev, .gpu_id = 0, .drm_render_minor = 128, .simd_count = 144, .gfx_target = 1030 };
        }
        fn beginG(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endG(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayG(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
    };
    var mock_ctx: u8 = 0;
    const vt: hal.DeviceHAL.VTable = .{
        .deinit = MockGpu.deinit,
        .initDevices = MockGpu.initDevs,
        .allocMem = MockGpu.allocMem,
        .importDmabuf = MockGpu.importDma,
        .freeMem = MockGpu.freeMem,
        .enablePeerAccess = MockGpu.peer,
        .loadHsaco = MockGpu.loadHsaco,
        .getKernel = MockGpu.getKernel,
        .createQueue = MockGpu.createQ,
        .destroyQueue = MockGpu.destroyQ,
        .submitKernel = MockGpu.submit,
        .submitKernelEx = MockGpu.submitEx,
        .flushQueue = MockGpu.flushQ,
        .submitBarrier = MockGpu.barrier,
        .waitSignal = MockGpu.waitSig,
        .pollSignal = MockGpu.pollSig,
        .submitCopyAsync = MockGpu.copyAsync,
        .submitCopyBatchAsync = MockGpu.copyBatchAsync,
        .copyH2D = MockGpu.copyH2D,
        .copyD2H = MockGpu.copyD2H,
        .allocSignal = MockGpu.allocSig,
        .freeSignal = MockGpu.freeSig,
        .simdCount = MockGpu.simd,
        .gfxTarget = MockGpu.gfx,
        .gpuInfo = MockGpu.info,
        .beginGraphCapture = MockGpu.beginG,
        .endGraphCapture = MockGpu.endG,
        .replayGraph = MockGpu.replayG,
    };

    var mc = ds41_cfg.defaultModelConfig();
    mc.num_hidden_layers = 2;
    mc.dspark_target_layer_ids_len = 2;
    mc.dspark_target_layer_ids[0] = 0;
    mc.dspark_target_layer_ids[1] = 1;
    mc.quant_format = .hi2_v6_0;

    const hi2_mat: weights_mod.Ds41Mat = .{ .hi2v6 = .{
        .desc = std.mem.zeroes(abi.Hix2Hi2V6Desc),
        .desc_va = 0x2000,
        .blob_bytes = 256,
    } };
    const lay_stub = weights_mod.LayerWeights{
        .arena = undefined,
        .hc_attn = .{ .fn_va = 0, .base_va = 0, .scale_va = 0 },
        .hc_ffn = .{ .fn_va = 0, .base_va = 0, .scale_va = 0 },
        .attn_norm_va = 0,
        .attn_norm_is_bf16 = false,
        .wq_a = hi2_mat,
        .q_norm_va = 0,
        .q_norm_is_bf16 = false,
        .wq_b = hi2_mat,
        .wkv = hi2_mat,
        .kv_norm_va = 0,
        .kv_norm_is_bf16 = false,
        .wo_a_groups = &.{},
        .wo_a_descs_va = 0x3000,
        .wo_b = hi2_mat,
        .attn_sink_va = 0,
        .ffn_norm_va = 0,
        .ffn_norm_is_bf16 = false,
        .gate_w_va = 0,
        .gate_w_is_bf16 = false,
        .gate_bias_va = 0,
        .experts = .{ .hi2v6 = .{
            .w1_descs_va = 0x4000,
            .w3_descs_va = 0x5000,
            .w2_descs_va = 0x6000,
            .w1_rows_local = 1536,
            .w1_cols = 5120,
            .w2_rows = 5120,
            .w2_cols_local = 1536,
            .w2_col_off = 0,
            .has_blk_scales = false,
            .n_experts_global = 128,
            .n_experts_local = 16,
            .is_ep = true,
            .ep_rank = 7,
            .ep_world = 8,
            .desc0_w1 = std.mem.zeroes(abi.Hix2Hi2V6Desc),
            .desc0_w2 = std.mem.zeroes(abi.Hix2Hi2V6Desc),
            .offloaded = false,
        } },
        .compress_ratio = 0,
        .kv_source_slot = null,
        .index_source_slot = null,
        .is_kv_source = false,
        .is_index_source = false,
    };
    const layers = try allocator.alloc(weights_mod.LayerWeights, 2);
    defer allocator.free(layers);
    layers[0] = lay_stub;
    layers[1] = lay_stub;

    var w_r7: weights_mod.DeepSeek41Weights = undefined;
    w_r7.mc = mc;
    w_r7.quant_mode = .hi2_v6;
    w_r7.has_offloaded_moe = false;
    w_r7.expert_pager = null;
    w_r7.embed_is_bf16 = false;
    w_r7.norm_is_bf16 = false;
    w_r7.head_is_bf16 = false;
    w_r7.embed_va = 0;
    w_r7.norm_va = 0;
    w_r7.head_va = 0;
    w_r7.layers = layers;
    w_r7.tp_plan = .{
        .tp_world = 8,
        .tp_rank = 7,
        .n_heads_local = 8,
        .head_start = 56,
        .o_groups_local = 1,
        .o_group_start = 7,
        .shared_active = false,
        .shared_sharded = true,
        .shared_inter_local = 384,
        .shared_inter_start = 0,
        .moe_is_ep = true,
        .n_experts_local = 16,
        .moe_inter_local = 1536,
        .moe_inter_start = 0,
        .head_sharded = true,
        .head_vocab_local = 16160,
        .head_vocab_offset = 7 * 16160,
    };
    var mtp_stub: mtp_mod.MtpWeights = undefined;
    mtp_stub.n_taps = 2;
    w_r7.mtp = mtp_stub;

    var rk7: RankState = undefined;
    rk7.rank = 7;
    rk7.dev_idx = 7;
    rk7.w = &w_r7;
    rk7.live_cus = 72;
    rk7.mla_max_split_k = 16;
    rk7.mega_argmax_val_va = 0x7000;
    rk7.mega_argmax_idx_va = 0x8000;
    rk7.res_va = 0;
    rk7.gates_va = 0;
    rk7.prev_gates_va = 0;
    rk7.mhc_part_va = 0;
    rk7.norm_out_va = 0;
    rk7.x_i8_va = 0;
    rk7.x_sc_va = 0;
    rk7.x_i8_alt_va = 0;
    rk7.x_sc_alt_va = 0;
    rk7.qr_va = 0;
    rk7.q_va = 0;
    rk7.kv_va = 0;
    rk7.comp_kv_tmp_va = 0;
    rk7.comp_gate_tmp_va = 0;
    rk7.q_idx_va = 0;
    rk7.w_idx_va = 0;
    rk7.scores_va = 0;
    rk7.cand_mask_va = 0;
    rk7.mla_part_o_va = 0;
    rk7.mla_part_lse_va = 0;
    rk7.o_va = 0;
    rk7.grouped_va = 0;
    rk7.delta_va = 0;
    rk7.router_sc_va = 0;
    rk7.router_ch_va = 0;
    rk7.eids_va = 0;
    rk7.eweights_va = 0;
    rk7.gate_buf_va = 0;
    rk7.up_buf_va = 0;
    rk7.routed_out_va = 0;
    rk7.shared_out_va = 0;
    rk7.hidden_last_va = 0;
    rk7.logits_s = .{ .va = 0, .offset = 0, .size = 0 };
    rk7.engram_emb_va = 0;
    rk7.engram_kv_va = 0;
    rk7.selected_slots = @splat(0);

    var rkv: RankKvState = undefined;
    rkv.window_va = 0x9000;
    rkv.main_kv_vas = @splat(0);
    rkv.index_k_vas = @splat(0);
    rkv.partial_kv_vas = @splat(0);
    rkv.partial_gate_vas = @splat(0);

    var kv: KvState = undefined;
    kv.kv_ring_active = false;
    kv.main_kv_is_i8 = true;
    kv.n_owners = 0;
    kv.window_cap = 128;

    var self_rn: Runner = undefined;
    self_rn.device = .{ .ctx = &mock_ctx, .vtable = &vt };
    self_rn.is_metal = false;
    self_rn.rcfg = .{ .allow_no_engram = true };
    self_rn.tp_group = null;
    self_rn.steer = null;
    self_rn.act_prog = null;
    self_rn.resid_capture = null;
    self_rn.expert_profile_sampler = null;
    self_rn.rank_dspark_taps_va = @splat(0);
    self_rn.rank_dspark_taps_va[0] = 0xAAAA0000;
    self_rn.rank_dspark_taps_va[7] = 0x77770000;
    self_rn.mega_profile_va = 0;

    var out_layers: [2]megakernel.Hix2Ds41MegaLayerDesc = undefined;
    var ext_eng = false;
    const st = self_rn.buildMegaRankConfig(&rk7, &rkv, &kv, 1, &out_layers, &ext_eng) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 0x77770000), st.dspark_taps_va);
    try std.testing.expectEqual(@as(u32, 2), st.dspark_n_taps);
    try std.testing.expect((st.state_flags & megakernel.ST_MAIN_KV_I8) != 0);
    try std.testing.expect((out_layers[0].flags & megakernel.LAY_DSPARK_TAP) != 0);
    try std.testing.expectEqual(@as(u32, 0), out_layers[0].pad0);
    try std.testing.expect((out_layers[1].flags & megakernel.LAY_DSPARK_TAP) != 0);
    try std.testing.expectEqual(@as(u32, 1), out_layers[1].pad0);
    try std.testing.expectEqual(@as(u32, 0), megakernel.decodeHierGroupFlag(st.state_flags));

    var tp_mock: tp_group_mod.TpGroup = undefined;
    tp_mock.state_vas = @splat(0);
    tp_mock.state_vas[7] = 0x55550000;
    tp_mock.world = 8;
    tp_mock.hier_mode = .auto;
    tp_mock.hier_group_size = 0;
    self_rn.tp_group = tp_mock;
    const st_flat = self_rn.buildMegaRankConfig(&rk7, &rkv, &kv, 1, &out_layers, &ext_eng) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 0x55550000), st_flat.p2p_state_va);
    try std.testing.expectEqual(@as(u32, 0), megakernel.decodeHierGroupFlag(st_flat.state_flags));

    self_rn.tp_group.?.hier_group_size = 4;
    const st_g4 = self_rn.buildMegaRankConfig(&rk7, &rkv, &kv, 1, &out_layers, &ext_eng) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 4), megakernel.decodeHierGroupFlag(st_g4.state_flags));

    self_rn.tp_group.?.hier_group_size = 2;
    const st_g2 = self_rn.buildMegaRankConfig(&rk7, &rkv, &kv, 1, &out_layers, &ext_eng) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 2), megakernel.decodeHierGroupFlag(st_g2.state_flags));

    self_rn.tp_group.?.hier_mode = .off;
    const st_off = self_rn.buildMegaRankConfig(&rk7, &rkv, &kv, 1, &out_layers, &ext_eng) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 0), megakernel.decodeHierGroupFlag(st_off.state_flags));

    self_rn.tp_group.?.hier_group_size = 0;
    self_rn.tp_group.?.hier_mode = .on;
    const st_on = self_rn.buildMegaRankConfig(&rk7, &rkv, &kv, 1, &out_layers, &ext_eng) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 4), megakernel.decodeHierGroupFlag(st_on.state_flags));
}

test "deepseek41 kv_ring_active resolve slots and enforce_zero_eager_decode guard" {
    const allocator = std.testing.allocator;
    const MockHal = struct {
        fn deinit(_: *anyopaque) void {}
        fn initDevs(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return error.InvalidGpu;
        }
        fn allocMem(_: *anyopaque, _: u32, _: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
            return error.InvalidGpu;
        }
        fn importDma(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.InvalidGpu;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn peer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            return error.InvalidGpu;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.InvalidGpu;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.InvalidGpu;
        }
        fn createQ(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.InvalidGpu;
        }
        fn destroyQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submit(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn flushQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn barrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn waitSig(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSig(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn copyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn copyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {}
        fn allocSig(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.InvalidGpu;
        }
        fn freeSig(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simd(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfx(_: *anyopaque, _: u32) u32 {
            return 1030;
        }
        fn info(_: *anyopaque, dev: u32) hal.GpuInfo {
            return .{ .dev_idx = dev, .gpu_id = 0, .drm_render_minor = 128, .simd_count = 144, .gfx_target = 1030 };
        }
        fn beginG(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endG(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayG(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
    };
    var mock_ctx: u8 = 0;
    const vt: hal.DeviceHAL.VTable = .{
        .deinit = MockHal.deinit,
        .initDevices = MockHal.initDevs,
        .allocMem = MockHal.allocMem,
        .importDmabuf = MockHal.importDma,
        .freeMem = MockHal.freeMem,
        .enablePeerAccess = MockHal.peer,
        .loadHsaco = MockHal.loadHsaco,
        .getKernel = MockHal.getKernel,
        .createQueue = MockHal.createQ,
        .destroyQueue = MockHal.destroyQ,
        .submitKernel = MockHal.submit,
        .submitKernelEx = MockHal.submitEx,
        .flushQueue = MockHal.flushQ,
        .submitBarrier = MockHal.barrier,
        .waitSignal = MockHal.waitSig,
        .pollSignal = MockHal.pollSig,
        .submitCopyAsync = MockHal.copyAsync,
        .submitCopyBatchAsync = MockHal.copyBatchAsync,
        .copyH2D = MockHal.copyH2D,
        .copyD2H = MockHal.copyD2H,
        .allocSignal = MockHal.allocSig,
        .freeSignal = MockHal.freeSig,
        .simdCount = MockHal.simd,
        .gfxTarget = MockHal.gfx,
        .gpuInfo = MockHal.info,
        .beginGraphCapture = MockHal.beginG,
        .endGraphCapture = MockHal.endG,
        .replayGraph = MockHal.replayG,
    };

    // 1. Multi-owner resolve item slots stay isolated for AQL graph replay.
    const specs = [_]mla_kvstream.OwnerSpec{
        .{ .n_host_blocks = 128, .n_ring_slots = 64, .block_bytes = 1024, .ratio = 2 },
        .{ .n_host_blocks = 128, .n_ring_slots = 64, .block_bytes = 1024, .ratio = 4 },
    };
    var ks = try mla_kvstream.MlaKvStream.init(allocator, null, &specs, .{
        .dev_idx = 0,
        .head_dim = 512,
        .elem_bytes = 2,
        .max_items = 2,
        .arch = arch_spec.specFor(.gfx1030),
        .skip_mem_available_check = true,
    });
    defer ks.deinit();

    try ks.writeResolveItemAt(0, .{ .selected_va = 0x1000, .pos_start = 10, .m_tokens = 1, .ratio = 2, .selected_k = 64, .selected_stride = 64, .use_sparse = 1 });
    try ks.writeResolveItemAt(1, .{ .selected_va = 0x2000, .pos_start = 10, .m_tokens = 1, .ratio = 4, .selected_k = 64, .selected_stride = 64, .use_sparse = 1 });
    const a0 = ks.makeResolveArgsAt(0, 0, 1);
    const a1 = ks.makeResolveArgsAt(1, 1, 1);
    try std.testing.expectEqual(@as(u64, @sizeOf(mla_kvstream.ResolveItem)), a1.items_va - a0.items_va);

    // 2. prepareRingResolveForReplay updates both owners' pos_start cleanly.
    var kv: KvState = undefined;
    kv.kv_ring_active = true;
    kv.ranks[0].kv_stream = ks;
    var dg: DecodeParityGraph = .{};
    defer dg.deinit(allocator);
    dg.n_ranks = 1;
    try dg.ranks[0].ring_items.append(allocator, .{ .item_idx = 0, .owner = 0, .ratio = 2, .selected_va = 0x1000, .selected_k = 64, .m_tokens = 1 });
    try dg.ranks[0].ring_items.append(allocator, .{ .item_idx = 1, .owner = 1, .ratio = 4, .selected_va = 0x2000, .selected_k = 64, .m_tokens = 1 });

    var w0: weights_mod.DeepSeek41Weights = undefined;
    w0.has_offloaded_moe = false;
    w0.expert_pager = null;
    w0.mc = ds41_cfg.defaultModelConfig();
    var ranks: [1]RankState = undefined;
    ranks[0].w = &w0;
    ranks[0].ids_s = .{ .va = 0, .offset = 0, .size = 16 };
    ranks[0].scratch_arena = .{ .buf = .{ .va = 0, .size = 0, .dev_idx = 0, .kind = .host_pinned, .handle = 0, .host_ptr = null }, .offset = 0 };
    var rn: Runner = undefined;
    rn.allocator = allocator;
    rn.io = std.testing.io;
    rn.device = .{ .ctx = &mock_ctx, .vtable = &vt };
    rn.is_metal = false;
    rn.prof_phases = true;
    rn.steer = null;
    rn.act_prog = null;
    rn.resid_capture = null;
    rn.expert_profile_sampler = null;
    rn.mega_mode = .off;
    rn.verify_logits_cap = 8;
    rn.dspark_taps_va = 0;
    rn.spotlight = null;
    rn.rcfg = .{ .allow_no_engram = true, .max_chunk = 256, .enforce_zero_eager_decode = true };
    rn.ranks = &ranks;
    rn.prefetch_eng = .{};
    kv.window_va = 0x9000;
    kv.window_cap = 128;

    try rn.prepareRingResolveForReplay(&dg, &kv, 77);
    const ks_after = &kv.ranks[0].kv_stream.?;
    try std.testing.expectEqual(@as(u32, 77), ks_after.host_resolve_items[0].pos_start);
    try std.testing.expectEqual(@as(u32, 77), ks_after.host_resolve_items[1].pos_start);
    try std.testing.expectEqual(@as(u64, 0x1000), ks_after.host_resolve_items[0].selected_va);
    try std.testing.expectEqual(@as(u64, 0x2000), ks_after.host_resolve_items[1].selected_va);

    // 3. enforce_zero_eager_decode rejects eager decode & verify when graph capture is disabled.
    const tok1 = [_]u32{42};
    try std.testing.expectError(error.EagerDecodeForbidden, rn.forwardStepWithPrefetch(&kv, &tok1, 4, null, false, null));
    const tok4 = [_]u32{ 1, 2, 3, 4 };
    var out_am: [4]u32 = undefined;
    try std.testing.expectError(error.EagerDecodeForbidden, rn.forwardVerifyStep(&kv, &tok4, 4, null, null, &out_am));
}

test "deepseek41 TrellisMX config validation, scratch sizing, and AQL decode graph patch" {
    const alloc = std.testing.allocator;
    var mc = ds41_cfg.defaultModelConfig();
    mc.quant_format = .trellismx;
    mc.hidden_size = 5120;
    mc.num_attention_heads = 64;
    mc.head_dim = 512;
    mc.q_lora_rank = 1536;
    mc.o_lora_rank = 512;
    mc.o_groups = 16;
    mc.intermediate_size = 2304;
    mc.shared_expert_intermediate_size = 2304;
    mc.n_routed_experts = 384;
    mc.vocab_size = 129_280;
    mc.engram_layer_mask = 0;
    mc.compress_ratios = @splat(0);
    mc.compress_ratios[0] = 1;
    mc.compress_ratios[1] = 2;
    mc.compress_ratios[2] = 2;
    mc.compress_ratios[3] = 2;
    mc.kv_source_layer_ids = @splat(-1);
    mc.kv_source_layer_ids[2] = 0;
    mc.kv_source_layer_ids[3] = 1;
    mc.kv_source_layer_ids_len = 4;

    try validateRunnerConfigEx(&mc, true, .kfd_aql);
    try validateRunnerConfigEx(&mc, true, .hip_thin);
    try validateRunnerConfigEx(&mc, true, .metal);

    const rcfg = RunnerConfig{ .max_seq_len = 262_144, .max_chunk = 2048 };
    const trellis_scr = Runner.estimateScratchBytesEx(&mc, rcfg, 8, 0, false, false, false, .trellismx);
    const trellis_metal_scr = Runner.estimateScratchBytesEx(&mc, rcfg, 1, 0, true, false, false, .trellismx);
    const hi2_scr = Runner.estimateScratchBytesEx(&mc, rcfg, 8, 0, false, false, false, .hi2_v6);
    // TrellisMX omits the 10 MiB w_i8_pf staging slab while keeping 96 KiB LUTs.
    try std.testing.expect(trellis_scr + 9 * 1024 * 1024 < hi2_scr);
    try std.testing.expect(trellis_metal_scr > 0);

    var ka_buf: [512]u8 = @splat(0);
    const pkt: aql_graph.RawAqlPacket = @splat(0);
    var dg = RankDecodeGraph{
        .segs = .{
            aql_graph.AqlGraph{
                .allocator = alloc,
                .device = undefined,
                .dev_idx = 0,
                .kernarg_buf = .{
                    .va = 0,
                    .size = ka_buf.len,
                    .handle = 0,
                    .host_ptr = &ka_buf,
                    .kind = .host_pinned,
                    .dev_idx = 0,
                },
                .kernarg_cap = ka_buf.len,
                .last_ka_off = 128,
            },
            null,
            null,
        },
        .seg_count = 1,
    };
    defer {
        dg.segs[0].?.packets.deinit(alloc);
        dg.patches.deinit(alloc);
    }
    try dg.segs[0].?.packets.append(alloc, pkt);
    try dg.segs[0].?.packets.append(alloc, pkt);
    try dg.segs[0].?.packets.append(alloc, pkt);
    try Runner.recordPatch(&dg.patches, &dg.segs[0], .{ .ka_off = 0, .kind = .kv_quant_i8_row_x, .owner = 0, .ratio = 2 });
    dg.segs[0].?.last_ka_off = 256;
    try Runner.recordPatch(&dg.patches, &dg.segs[0], .{ .ka_off = 0, .kind = .kv_i8_blk_wk_out, .owner = 0, .ratio = 2 });
    dg.segs[0].?.last_ka_off = 384;
    try Runner.recordPatch(&dg.patches, &dg.segs[0], .{ .ka_off = 0, .kind = .kv_i8_blk_pf_wk_out, .owner = 0, .ratio = 2 });

    var kv: KvState = undefined;
    kv.ranks[0].main_kv_vas = @splat(0);
    kv.ranks[0].index_k_vas = @splat(0);
    kv.ranks[0].main_kv_vas[0] = 0x100000;
    kv.ranks[0].index_k_vas[0] = 0x200000;
    kv.ranks[0].main_kv_is_i8 = false;
    const rk_dummy: RankState = .{ .comp_kv_stage_va = 0, .rank = 0, .dev_idx = 0, .is_rdna2 = true, .is_rdna3 = false, .owns_q = false, .q = undefined, .sig = undefined, .owns_sig = false, .sig_ptr = undefined, .w = undefined, .k = undefined, .scratch_arena = undefined, .ids_s = undefined, .res_va = 0, .gates_va = 0, .prev_gates_va = 0, .mhc_part_va = 0, .router_sc_va = 0, .router_ch_va = 0, .layer_in_va = 0, .norm_out_va = 0, .x_i8_va = 0, .x_sc_va = 0, .x_i8_alt_va = 0, .x_sc_alt_va = 0, .w_i8_pf_va = 0, .qr_va = 0, .q_va = 0, .kv_va = 0, .q_idx_va = 0, .w_idx_va = 0, .scores_va = 0, .cand_mask_va = 0, .selected_slots = @splat(0), .o_va = 0, .mla_part_o_va = 0, .mla_part_lse_va = 0, .grouped_va = 0, .delta_va = 0, .comp_kv_tmp_va = 0, .comp_gate_tmp_va = 0, .eids_s = undefined, .eweights_s = undefined, .eids_offset = 0, .eids_va = 0, .eweights_va = 0, .moe_act_eids_va = 0, .moe_act_offs_va = 0, .moe_sorted_pairs_va = 0, .moe_num_pad_va = 0, .moe_chunks_va = 0, .moe_slot_map_s = undefined, .moe_sorted_ids_va = 0, .moe_expert_ids_va = 0, .moe_n_pad_va = 0, .moe_cta_info_va = 0, .moe_n_cta_va = 0, .moe_groups_va = 0, .moe_num_uniq_va = 0, .gate_buf_va = 0, .up_buf_va = 0, .routed_out_va = 0, .shared_out_va = 0, .hidden_last_va = 0, .logits_s = undefined, .argmax_val_s = undefined, .next_tok_s = undefined };
    Runner.patchDecodeGraphRank(&dg, &rk_dummy, &kv.ranks[0], 10, &mc);

    const expected_main_va: u64 = 0x100000 + @as(u64, 5) * mc.head_dim * 2;
    const expected_idx_va: u64 = 0x200000 + @as(u64, 5) * mc.indexer_head_dim * 2;
    try std.testing.expectEqual(expected_main_va, std.mem.readInt(u64, ka_buf[128 + @offsetOf(abi.Hix2Ds41QuantI8RowArgs, "x_va") ..][0..8], .little));
    try std.testing.expectEqual(expected_idx_va, std.mem.readInt(u64, ka_buf[256 + @offsetOf(abi.Hix2Ds41I8BlkGemvArgs, "out_va") ..][0..8], .little));
    try std.testing.expectEqual(expected_idx_va, std.mem.readInt(u64, ka_buf[384 + @offsetOf(abi.Hix2V6PfDot4Args, "out_va") ..][0..8], .little));

    // Also verify int8 KV + m=6 verify graph patching and zero-eager non-empty validation.
    var ka_i8: [640]u8 = @splat(0);
    var pkt_score: aql_graph.RawAqlPacket = @splat(0);
    std.mem.writeInt(u16, pkt_score[4..6], 256, .little);
    var dg_i8 = RankDecodeGraph{
        .segs = .{
            aql_graph.AqlGraph{
                .allocator = alloc,
                .device = undefined,
                .dev_idx = 0,
                .kernarg_buf = .{
                    .va = 0,
                    .size = ka_i8.len,
                    .handle = 0,
                    .host_ptr = &ka_i8,
                    .kind = .host_pinned,
                    .dev_idx = 0,
                },
                .kernarg_cap = ka_i8.len,
                .last_ka_off = 0,
            },
            null,
            null,
        },
        .seg_count = 1,
    };
    defer {
        dg_i8.segs[0].?.packets.deinit(alloc);
        dg_i8.patches.deinit(alloc);
    }
    try dg_i8.segs[0].?.packets.append(alloc, pkt);
    try Runner.recordPatch(&dg_i8.patches, &dg_i8.segs[0], .{ .ka_off = 0, .kind = .kv_quant_i8_row_x, .owner = 0, .ratio = 2, .m_tokens = 6 });
    dg_i8.segs[0].?.last_ka_off = 128;
    try dg_i8.segs[0].?.packets.append(alloc, pkt);
    try Runner.recordPatch(&dg_i8.patches, &dg_i8.segs[0], .{ .ka_off = 0, .kind = .kv_quant_i8_dst, .owner = 0, .ratio = 2, .m_tokens = 6 });
    dg_i8.segs[0].?.last_ka_off = 256;
    try dg_i8.segs[0].?.packets.append(alloc, pkt);
    try Runner.recordPatch(&dg_i8.patches, &dg_i8.segs[0], .{ .ka_off = 0, .kind = .kv_i8_blk_wk_out, .owner = 0, .ratio = 2, .m_tokens = 6 });
    dg_i8.segs[0].?.last_ka_off = 384;
    try dg_i8.segs[0].?.packets.append(alloc, pkt_score);
    try Runner.recordPatch(&dg_i8.patches, &dg_i8.segs[0], .{ .ka_off = 0, .kind = .idx_score_i8_bn64, .owner = 0, .ratio = 2, .m_tokens = 6 });
    dg_i8.segs[0].?.last_ka_off = 512;
    try dg_i8.segs[0].?.packets.append(alloc, pkt);
    try Runner.recordPatch(&dg_i8.patches, &dg_i8.segs[0], .{ .ka_off = 0, .kind = .kv_i8_blk_pf_wk_out, .owner = 0, .ratio = 2, .m_tokens = 6 });

    kv.ranks[0].main_kv_is_i8 = true;
    kv.ranks[0].main_kv_row_bytes = kvMainRowBytes(mc.head_dim, true);
    var rk_i8 = rk_dummy;
    rk_i8.comp_kv_stage_va = 0x300000;
    Runner.patchDecodeGraphRank(&dg_i8, &rk_i8, &kv.ranks[0], 130, &mc);
    const expected_i8_dst: u64 = 0x100000 + @as(u64, 65) * kv.ranks[0].main_kv_row_bytes;
    const expected_idx_i8_va: u64 = 0x200000 + @as(u64, 65) * mc.indexer_head_dim * 2;
    try std.testing.expectEqual(@as(u64, 0x300000), std.mem.readInt(u64, ka_i8[0 + @offsetOf(abi.Hix2Ds41QuantI8RowArgs, "x_va") ..][0..8], .little));
    try std.testing.expectEqual(expected_i8_dst, std.mem.readInt(u64, ka_i8[128 + @offsetOf(abi.Hix2Ds41KvQuantI8G32Args, "dst_i8_va") ..][0..8], .little));
    try std.testing.expectEqual(expected_idx_i8_va, std.mem.readInt(u64, ka_i8[256 + @offsetOf(abi.Hix2Ds41I8BlkGemvArgs, "out_va") ..][0..8], .little));
    try std.testing.expectEqual(@as(u32, 68), std.mem.readInt(u32, ka_i8[384 + @offsetOf(abi.Hix2Ds41IndexerScoreI8Args, "kv_len") ..][0..4], .little));
    try std.testing.expectEqual(@as(u32, 2 * 256), std.mem.readInt(u32, dg_i8.segs[0].?.packets.items[3][12..16], .little));
    try std.testing.expectEqual(expected_idx_i8_va, std.mem.readInt(u64, ka_i8[512 + @offsetOf(abi.Hix2V6PfDot4Args, "out_va") ..][0..8], .little));
    const g_ptrs = [_]*const aql_graph.AqlGraph{&(dg_i8.segs[0].?)};
    try aql_graph.validateMultiRankGraphsNonEmpty(&g_ptrs, true);
}

test "deepseek41 isMegaEnabled keeps megakernel opt-in (.auto => false) and respects guards" {
    var w0: weights_mod.DeepSeek41Weights = undefined;
    w0.quant_mode = .hi2_v6;
    w0.has_offloaded_moe = false;
    w0.expert_pager = null;
    var ranks: [1]RankState = undefined;
    ranks[0].w = &w0;
    ranks[0].is_rdna2 = true;
    ranks[0].engram_fitq2 = null;
    ranks[0].fitq2_expert_forward = null;
    ranks[0].dense_fitq2 = null;
    var kv: KvState = undefined;
    kv.kv_ring_active = false;
    var rn: Runner = undefined;
    rn.is_metal = false;
    rn.mega_mode = .auto;
    rn.ranks = &ranks;
    rn.steer = null;
    rn.act_prog = null;
    rn.resid_capture = null;
    rn.expert_profile_sampler = null;

    // Auto stays off on RDNA2 and non-RDNA2; explicit .on enables only when eligible.
    try std.testing.expect(!rn.isMegaEnabled(&kv));
    ranks[0].is_rdna2 = false;
    try std.testing.expect(!rn.isMegaEnabled(&kv));
    rn.mega_mode = .on;
    try std.testing.expect(rn.isMegaEnabled(&kv));
    ranks[0].is_rdna2 = true;
    try std.testing.expect(rn.isMegaEnabled(&kv));
    rn.mega_mode = .off;
    try std.testing.expect(!rn.isMegaEnabled(&kv));

    rn.mega_mode = .on;
    w0.quant_mode = .trellismx;
    try std.testing.expect(!rn.isMegaEnabled(&kv));
    w0.quant_mode = .hi2_v6;
    rn.is_metal = true;
    try std.testing.expect(!rn.isMegaEnabled(&kv));
    rn.is_metal = false;
    kv.kv_ring_active = true;
    try std.testing.expect(!rn.isMegaEnabled(&kv));
    kv.kv_ring_active = false;
    w0.has_offloaded_moe = true;
    try std.testing.expect(!rn.isMegaEnabled(&kv));
    w0.has_offloaded_moe = false;
    w0.expert_pager = @ptrFromInt(0x1000);
    try std.testing.expect(!rn.isMegaEnabled(&kv));
    w0.expert_pager = null;
    ranks[0].engram_fitq2 = .{ .kernels = .{}, .scratch = std.mem.zeroes(fitq2_projection.Scratch) };
    try std.testing.expect(!rn.isMegaEnabled(&kv));
    ranks[0].engram_fitq2 = null;
    ranks[0].fitq2_expert_forward = std.mem.zeroes(fitq2_experts.Forward);
    try std.testing.expect(!rn.isMegaEnabled(&kv));
}

test "deepseek41 deriveMhcNormSubChunk keeps res_va within LLC budget on gfx1030" {
    const v620 = arch_spec.specFor(.gfx1030);
    // V620 LLC threshold = 96 MiB; per-token FP32 res_va = 4 * 5120 * 4 = 81920 B.
    // 96 MiB / 81920 = 1228 -> wave-aligned to 1216 tokens.
    try std.testing.expectEqual(@as(u32, 1216), deriveMhcNormSubChunk(v620, 2048, 4, 5120, true));
    // Below threshold stays single-shot.
    try std.testing.expectEqual(@as(u32, 1024), deriveMhcNormSubChunk(v620, 1024, 4, 5120, true));
    try std.testing.expectEqual(@as(u32, 1), deriveMhcNormSubChunk(v620, 1, 4, 5120, true));
    // FP16 residual halves footprint so m=2048 fits in one pass.
    try std.testing.expectEqual(@as(u32, 2048), deriveMhcNormSubChunk(v620, 2048, 4, 5120, false));
}

test "deepseek41 engramSdot4StagingScOff fits aligned E4M3 + UE8M0 inside engram_emb_va" {
    const m: u32 = 2048;
    const n_cols: u32 = 6;
    const hd: u32 = 1024;
    const k: u32 = n_cols * hd;
    const q_bytes: usize = @as(usize, m) * k;
    const sc_bytes: usize = @as(usize, m) * (k / 32);
    const emb_bytes: usize = q_bytes * 2;
    const sc_off = Runner.engramSdot4StagingScOff(m, n_cols, hd, k, q_bytes, sc_bytes, emb_bytes).?;
    try std.testing.expectEqual(q_bytes, sc_off);
    try std.testing.expect((sc_off & 255) == 0);
    try std.testing.expect(sc_off + sc_bytes <= emb_bytes);
    // Rejects small decode batches, unaligned bytes, mismatched k_cols, and undersized arenas.
    try std.testing.expect(Runner.engramSdot4StagingScOff(8, n_cols, hd, k, q_bytes, sc_bytes, emb_bytes) == null);
    try std.testing.expect(Runner.engramSdot4StagingScOff(9, 1, 32, 32, 288, 9, 576) == null);
    try std.testing.expect(Runner.engramSdot4StagingScOff(m, n_cols, hd, k - 32, q_bytes, sc_bytes, emb_bytes) == null);
    try std.testing.expect(Runner.engramSdot4StagingScOff(m, n_cols, hd, k, q_bytes, sc_bytes, sc_off + sc_bytes - 1) == null);
}

pub fn harvestGpuPhaseSignals(
    device: hal.DeviceHAL,
    sigs: []const hal.Signal,
    buckets: []const u8,
    sys_freq: u64,
    out_ms: *[PROF_BUCKET_COUNT]f64,
) void {
    if (sigs.len < 2 or buckets.len < sigs.len or sys_freq == 0) return;
    const freq_f: f64 = @floatFromInt(sys_freq);
    var prev_ts: u64 = 0;
    for (sigs, buckets) |*sig, b| {
        const ts = device.readSignalTs(sig);
        const cur = if (ts.end_ts != 0) ts.end_ts else ts.start_ts;
        if (cur == 0) continue;
        if (prev_ts != 0 and cur >= prev_ts and b < out_ms.len) {
            out_ms[b] += (@as(f64, @floatFromInt(cur - prev_ts)) * 1000.0) / freq_f;
        }
        prev_ts = cur;
    }
}

test "deepseek41 deriveDynamicIdxSubChunk scales sub_m with actual row stride" {
    // 64 * 262144 = 16,777,216 floats buffer.
    const cap: usize = 64 * 262_144;
    // Dense ratio=1 at 65K -> 256 tokens per launch (4x fewer than worst-case 64).
    try std.testing.expectEqual(@as(u32, 256), deriveDynamicIdxSubChunk(cap, 65_536, 2048, 64));
    // Dense ratio=2 at 32K -> 512 tokens per launch (8x fewer).
    try std.testing.expectEqual(@as(u32, 512), deriveDynamicIdxSubChunk(cap, 32_768, 2048, 64));
    // Compact cand_idx_cap=2048 -> single launch covering all 2048 tokens.
    try std.testing.expectEqual(@as(u32, 2048), deriveDynamicIdxSubChunk(cap, 2048, 2048, 1));
    // Compact cand_idx_cap=16384 -> 1024 tokens per launch.
    try std.testing.expectEqual(@as(u32, 1024), deriveDynamicIdxSubChunk(cap, 16_384, 2048, 1));
}

test "deepseek41 harvestGpuPhaseSignals accumulates AmdSignal end_ts deltas without syncAll" {
    const Mock = struct {
        fn readTs(_: *anyopaque, sig: *const hal.Signal) hal.SignalTimestamps {
            return .{ .start_ts = sig.handle_va, .end_ts = sig.handle_va };
        }
    };
    const vt = hal.DeviceHAL.VTable{
        .initDevices = undefined,
        .deinit = undefined,
        .allocMem = undefined,
        .importDmabuf = undefined,
        .freeMem = undefined,
        .enablePeerAccess = undefined,
        .loadHsaco = undefined,
        .getKernel = undefined,
        .createQueue = undefined,
        .destroyQueue = undefined,
        .submitKernel = undefined,
        .submitKernelEx = undefined,
        .flushQueue = undefined,
        .submitBarrier = undefined,
        .waitSignal = undefined,
        .pollSignal = undefined,
        .submitCopyAsync = undefined,
        .submitCopyBatchAsync = undefined,
        .copyH2D = undefined,
        .copyD2H = undefined,
        .allocSignal = undefined,
        .freeSignal = undefined,
        .simdCount = undefined,
        .gfxTarget = undefined,
        .beginGraphCapture = undefined,
        .endGraphCapture = undefined,
        .replayGraph = undefined,
        .readSignalTs = Mock.readTs,
    };
    var dummy_ctx: u8 = 0;
    const dev = hal.DeviceHAL{ .ctx = @ptrCast(&dummy_ctx), .vtable = &vt };
    const sigs = [_]hal.Signal{
        .{ .handle_va = 1_000_000, .host_ptr = null },
        .{ .handle_va = 1_500_000, .host_ptr = null },
        .{ .handle_va = 3_000_000, .host_ptr = null },
        .{ .handle_va = 3_250_000, .host_ptr = null },
    };
    const buckets = [_]u8{ 0xFF, 0, 2, 0 };
    var acc: [PROF_BUCKET_COUNT]f64 = @splat(0.0);
    harvestGpuPhaseSignals(dev, &sigs, &buckets, 1_000_000_000, &acc);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), acc[0], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.50), acc[2], 1e-9);
}

test "deepseek41 TP=W comp_idx token sharding handles uneven tails, empty ranks, causal offsets, and allGather chunking" {
    // 1. Even split: m=2048, W=8 -> 256 tokens/rank, zero padding.
    try std.testing.expectEqual(@as(usize, 2048), computeSelAllocRows(2048, 8));
    try std.testing.expectEqual(@as(usize, 256), computeIdxSelShardRows(2048, 8));
    for (0..8) |r| {
        const s = computeIdxTokenShard(2048, 8, r);
        try std.testing.expectEqual(@as(u32, 256), s.m_chunk);
        try std.testing.expectEqual(@as(u32, @intCast(r * 256)), s.m_start);
        try std.testing.expectEqual(@as(u32, 256), s.m_loc);
    }

    // 2. Uneven split: m=2001, W=8 -> m_chunk=251, rank 7 gets 244, padded rows=2008.
    try std.testing.expectEqual(@as(usize, 2008), computeSelAllocRows(2001, 8));
    try std.testing.expectEqual(@as(usize, 251), computeIdxSelShardRows(2001, 8));
    var covered: u32 = 0;
    const start_pos: u32 = 235_000;
    for (0..8) |r| {
        const s = computeIdxTokenShard(2001, 8, r);
        try std.testing.expectEqual(@as(u32, 251), s.m_chunk);
        try std.testing.expectEqual(covered, s.m_start);
        try std.testing.expectEqual(start_pos + covered, start_pos + s.m_start);
        const exp_loc: u32 = if (r < 7) 251 else 244;
        try std.testing.expectEqual(exp_loc, s.m_loc);
        covered += s.m_loc;
    }
    try std.testing.expectEqual(@as(u32, 2001), covered);

    // 3. Tail empty rank: m=73, W=16 -> m_chunk=5, ranks 0..13 get 5, rank 14 gets 3, rank 15 gets 0.
    try std.testing.expectEqual(@as(usize, 80), computeSelAllocRows(73, 16));
    try std.testing.expectEqual(@as(usize, 5), computeIdxSelShardRows(73, 16));
    covered = 0;
    for (0..16) |r| {
        const s = computeIdxTokenShard(73, 16, r);
        try std.testing.expectEqual(@as(u32, 5), s.m_chunk);
        try std.testing.expectEqual(@as(u32, @intCast(r * 5)), s.m_start);
        const exp_loc: u32 = if (r < 14) 5 else if (r == 14) 3 else 0;
        try std.testing.expectEqual(exp_loc, s.m_loc);
        covered += s.m_loc;
    }
    try std.testing.expectEqual(@as(u32, 73), covered);

    // 4. TP=1 sizing remains unpadded with zero shard buffer.
    try std.testing.expectEqual(@as(usize, 2001), computeSelAllocRows(2001, 1));
    try std.testing.expectEqual(@as(usize, 0), computeIdxSelShardRows(2001, 1));

    // 5. Gating policy + candidate-source consistency when downstream ratio yields max_c_rows < 4096.
    try std.testing.expect(shouldShardCompIdx(false, 8, true, false, true, 2048, 118_524, false, true));
    try std.testing.expect(!shouldShardCompIdx(false, 8, true, false, true, 63, 118_524, false, true));
    try std.testing.expect(!shouldShardCompIdx(false, 8, true, false, true, 2048, 4095, false, true));
    try std.testing.expect(shouldShardCompIdx(false, 8, true, false, true, 2048, 3671, true, true));
    try std.testing.expect(!shouldShardCompIdx(false, 8, true, true, true, 2048, 118_524, false, true));
    try std.testing.expect(!shouldShardCompIdx(true, 8, true, false, true, 2048, 118_524, false, true));
    try std.testing.expect(!shouldShardCompIdx(false, 1, true, false, true, 2048, 118_524, false, true));

    // 6. allGather byte sizing & max_bytes chunking (m=2048, W=8, topk=2048 -> 2 MiB/rank, 16 MiB total).
    const per_rank_u32: usize = 256 * 2048;
    try std.testing.expectEqual(@as(usize, 2 * 1024 * 1024), per_rank_u32 * 4);
    try std.testing.expectEqual(@as(usize, 1), computeIdxAllGatherChunks(per_rank_u32, 20 * 1024 * 1024));
    try std.testing.expectEqual(@as(usize, 2), computeIdxAllGatherChunks(per_rank_u32, 1024 * 1024));
    try std.testing.expectEqual(@as(usize, 4), computeIdxAllGatherChunks(per_rank_u32, 512 * 1024));
    // Odd byte budget: 251 * 2048 * 4 = 2,056,192 B > 1 MiB -> 2 chunks.
    try std.testing.expectEqual(@as(usize, 2), computeIdxAllGatherChunks(251 * 2048, 1024 * 1024));
    try std.testing.expectEqual(@as(usize, 0), computeIdxAllGatherChunks(0, 1024 * 1024));
}

test "deepseek41 #307 and #308 policy gates and deterministic merge" {
    // #307 shared-KV latent materialization gate
    try std.testing.expect(shouldMaterializeSharedKv(false, 4, 5, 8192, 4, 512, true));
    try std.testing.expect(!shouldMaterializeSharedKv(false, 4, 1, 8192, 4, 512, true));
    try std.testing.expect(!shouldMaterializeSharedKv(false, 4, 5, 2048, 4, 512, true));
    try std.testing.expect(!shouldMaterializeSharedKv(false, 4, 5, 131_072, 4, 512, true));
    try std.testing.expect(!shouldMaterializeSharedKv(false, 2, 5, 8192, 4, 512, true));
    try std.testing.expect(!shouldMaterializeSharedKv(false, 4, 5, 8192, 1, 512, true));

    // #308 Part A verify query-row sharding gate (TP=4, m=2..48, ctx<=262K)
    try std.testing.expect(shouldShardDecodeIdxQueryRows(false, 4, true, false, true, 5, 204_816, 102_408, true));
    try std.testing.expect(shouldShardDecodeIdxQueryRows(false, 4, true, false, true, 48, 262_144, 131_072, true));
    try std.testing.expect(!shouldShardDecodeIdxQueryRows(false, 4, true, false, true, 1, 204_816, 102_408, true));
    try std.testing.expect(!shouldShardDecodeIdxQueryRows(false, 4, true, false, true, 49, 204_816, 102_408, true));
    try std.testing.expect(!shouldShardDecodeIdxQueryRows(false, 4, true, false, true, 5, 262_145, 131_072, true));
    try std.testing.expect(!shouldShardDecodeIdxQueryRows(false, 8, true, false, true, 5, 204_816, 102_408, true));

    // #308 Part B single-token position sharding gate (TP=4, m=1, ctx>=200K)
    try std.testing.expect(shouldShardDecodeIdxPositions(false, 4, true, false, true, 1, 200_000, true));
    try std.testing.expect(shouldShardDecodeIdxPositions(false, 4, true, false, true, 1, 450_000, true));
    try std.testing.expect(!shouldShardDecodeIdxPositions(false, 4, true, false, true, 1, 199_999, true));
    try std.testing.expect(!shouldShardDecodeIdxPositions(false, 4, true, false, true, 2, 200_000, true));

    // Disjoint full-coverage position shards
    var covered: u32 = 0;
    for (0..4) |r| {
        const s = computeIdxPosShardRange(100_003, 4, r);
        try std.testing.expectEqual(covered, s.c_start);
        covered += s.c_len;
    }
    try std.testing.expectEqual(@as(u32, 100_003), covered);

    // Deterministic tie-break merge (ties break by smaller id; -0.0 == +0.0; id < 0 loses)
    const scores = [_]f32{ -0.0, 2.5, 2.5, 0.0, 99.0, -3.0, 2.5 };
    const ids = [_]i32{ 10, 42, 7, 3, -1, 1, 9 };
    var out: [7]i32 = undefined;
    mergeIdxTopkPairsCpu(&scores, &ids, &out);
    try std.testing.expectEqualSlices(i32, &.{ 7, 9, 42, 3, 10, 1, -1 }, &out);
}

test "selectMhcGatesP1Chunks scales chunks dynamically from live_cus and caps at 64" {
    try std.testing.expectEqual(@as(u32, 16), Runner.selectMhcGatesP1Chunks(72, 2048, 5120));
    try std.testing.expectEqual(@as(u32, 32), Runner.selectMhcGatesP1Chunks(72, 1024, 5120));
    try std.testing.expectEqual(@as(u32, 64), Runner.selectMhcGatesP1Chunks(72, 512, 5120));
    try std.testing.expectEqual(@as(u32, 64), Runner.selectMhcGatesP1Chunks(72, 256, 5120));
    try std.testing.expectEqual(@as(u32, 64), Runner.selectMhcGatesP1Chunks(72, 64, 5120));
    try std.testing.expectEqual(@as(u32, 16), Runner.selectMhcGatesP1Chunks(96, 2048, 5120));
    try std.testing.expectEqual(@as(u32, 16), Runner.selectMhcGatesP1Chunks(72, 16, 16));
}

test "computeSpanSubChunkRangeBalanced keeps final DSpark tap sub-chunk >= min_tail" {
    // 14834 = 7*2048 + 498 -> rebalance last 2 chunks (2546) to 1273 + 1273 >= 517
    const r5 = Runner.computeSpanSubChunkRangeBalanced(14_834, 2048, 5, 517);
    const r6 = Runner.computeSpanSubChunkRangeBalanced(14_834, 2048, 6, 517);
    const r7 = Runner.computeSpanSubChunkRangeBalanced(14_834, 2048, 7, 517);
    try std.testing.expectEqual(@as(usize, 10_240), r5.start);
    try std.testing.expectEqual(@as(usize, 2048), r5.len);
    try std.testing.expectEqual(@as(usize, 12_288), r6.start);
    try std.testing.expectEqual(@as(usize, 1273), r6.len);
    try std.testing.expectEqual(@as(usize, 13_561), r7.start);
    try std.testing.expectEqual(@as(usize, 1273), r7.len);
    // Already large enough tail -> unchanged
    const r_ok = Runner.computeSpanSubChunkRangeBalanced(15_360, 2048, 7, 517);
    try std.testing.expectEqual(@as(usize, 14_336), r_ok.start);
    try std.testing.expectEqual(@as(usize, 1024), r_ok.len);
    // min_tail=0 -> unchanged
    const r_off = Runner.computeSpanSubChunkRangeBalanced(14_834, 2048, 7, 0);
    try std.testing.expectEqual(@as(usize, 498), r_off.len);
}

test "deepseek41 TP=W mhc_gates sharding handles uneven tails, empty ranks, gating, and allGather sizing" {
    // 1. Even split: m=2048, W=8 -> 256 tokens/rank (20 MiB res_va/rank < 128 MiB L3), 24 KiB allGather/rank.
    try std.testing.expectEqual(@as(usize, 2048), computeSelAllocRows(2048, 8));
    try std.testing.expectEqual(@as(usize, 256 * mhc_gates_cols * 4), computeIdxSelShardRows(2048, 8) * mhc_gates_cols * 4);
    const even_u32: usize = @as(usize, computeIdxTokenShard(2048, 8, 0).m_chunk) * mhc_gates_cols;
    try std.testing.expectEqual(@as(usize, 6144), even_u32);
    try std.testing.expectEqual(@as(usize, 24 * 1024), even_u32 * 4);
    try std.testing.expectEqual(@as(usize, 1), computeIdxAllGatherChunks(even_u32, 20 * 1024 * 1024));

    // 2. Uneven split: m=2001, W=8 -> m_chunk=251, padded out_gates=2008*24, rank 7 has 244 active rows.
    const odd_alloc_bytes = computeSelAllocRows(2001, 8) * mhc_gates_cols * 4;
    const odd_shard_bytes = computeIdxSelShardRows(2001, 8) * mhc_gates_cols * 4;
    try std.testing.expectEqual(@as(usize, 2008 * 24 * 4), odd_alloc_bytes);
    try std.testing.expectEqual(@as(usize, 251 * 24 * 4), odd_shard_bytes);
    try std.testing.expectEqual(odd_alloc_bytes, odd_shard_bytes * 8);
    var covered: u32 = 0;
    for (0..8) |r| {
        const s = computeIdxTokenShard(2001, 8, r);
        try std.testing.expectEqual(@as(u32, 251), s.m_chunk);
        try std.testing.expectEqual(covered, s.m_start);
        try std.testing.expectEqual(@as(u32, if (r < 7) 251 else 244), s.m_loc);
        // Every gathered slot [r * m_chunk .. (r + 1) * m_chunk) fits inside padded out_gates_va.
        try std.testing.expect((r + 1) * @as(usize, s.m_chunk) * mhc_gates_cols * 4 <= odd_alloc_bytes);
        covered += s.m_loc;
    }
    try std.testing.expectEqual(@as(u32, 2001), covered);

    // 3. Smaller uneven m=65, W=16 -> m_chunk=5, ranks 13..15 empty (m_loc=0), padded alloc covers 80 rows.
    const small_alloc_bytes = computeSelAllocRows(65, 16) * mhc_gates_cols * 4;
    try std.testing.expectEqual(@as(usize, 80 * 24 * 4), small_alloc_bytes);
    try std.testing.expectEqual(@as(usize, 5 * 24 * 4), computeIdxSelShardRows(65, 16) * mhc_gates_cols * 4);
    covered = 0;
    for (0..16) |r| {
        const s = computeIdxTokenShard(65, 16, r);
        try std.testing.expectEqual(@as(u32, 5), s.m_chunk);
        try std.testing.expectEqual(@as(u32, if (r < 13) 5 else 0), s.m_loc);
        try std.testing.expect((r + 1) * @as(usize, s.m_chunk) * mhc_gates_cols * 4 <= small_alloc_bytes);
        covered += s.m_loc;
    }
    try std.testing.expectEqual(@as(u32, 65), covered);

    // 4. All runtime m <= max_m fit cleanly inside max_m's padded allocation and shard buffer.
    const max_alloc_rows = computeSelAllocRows(2048, 8);
    const max_shard_rows = computeIdxSelShardRows(2048, 8);
    for ([_]u32{ 64, 65, 127, 255, 257, 1023, 2001, 2048 }) |mt| {
        const s0 = computeIdxTokenShard(mt, 8, 0);
        try std.testing.expect(@as(usize, s0.m_chunk) <= max_shard_rows);
        try std.testing.expect(@as(usize, s0.m_chunk) * 8 <= max_alloc_rows);
    }

    // 5. Gating policy: non-metal, TP>1, tp_group present, no graph capture, m>=64, shard buf present.
    try std.testing.expect(shouldShardMhcGates(false, 8, true, false, 2048, true));
    try std.testing.expect(shouldShardMhcGates(false, 8, true, false, 64, true));
    try std.testing.expect(!shouldShardMhcGates(false, 8, true, false, 63, true));
    try std.testing.expect(!shouldShardMhcGates(false, 8, true, true, 2048, true));
    try std.testing.expect(!shouldShardMhcGates(false, 8, false, false, 2048, true));
    try std.testing.expect(!shouldShardMhcGates(false, 1, true, false, 2048, true));
    try std.testing.expect(!shouldShardMhcGates(true, 8, true, false, 2048, true));
    try std.testing.expect(!shouldShardMhcGates(false, 8, true, false, 2048, false));

    // 6. AllGather chunking handles tight max_bytes budgets cleanly.
    try std.testing.expectEqual(@as(usize, 2), computeIdxAllGatherChunks(251 * mhc_gates_cols, 16 * 1024));
    try std.testing.expectEqual(@as(usize, 1), computeIdxAllGatherChunks(251 * mhc_gates_cols, 32 * 1024));
}

pub fn canUseDirectDenseSoaFast(desc: abi.Hix2Hi2V6Desc, m_tokens: u32, r: u32, k_cols: u32) bool {
    const k_direct_fast_mask: u64 = (@as(u64, 1) << 1) |
        (@as(u64, 1) << 2) |
        (@as(u64, 1) << 5) |
        (@as(u64, 1) << 6) |
        (@as(u64, 1) << 17) |
        (@as(u64, 1) << 33);
    if (m_tokens < 17) return false;
    if ((desc.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0) return false;
    if ((desc.flags & abi.HIX2_HI2V6_FLAG_HAS_CB3) != 0) return false;
    if (desc.blk_k != 0) return false;
    if ((k_cols & 63) != 0 or r < 128 or (r & 127) != 0) return false;
    if (desc.uniform_cid < 0) return false;
    return (weights_mod.hi2DescCidMaskBit(desc) & k_direct_fast_mask) != 0;
}

pub fn canBatchWoASoaFast(
    groups: []const weights_mod.Ds41Mat,
    m_tokens: u32,
    o_rank: u32,
    o_grp_in: u32,
    live_cus: u32,
) bool {
    if (groups.len <= 1 or m_tokens < 48) return false;
    const ctas: u64 = @as(u64, (o_rank + 127) / 128) * @as(u64, (m_tokens + 63) / 64) * @as(u64, groups.len);
    if (live_cus > 0 and ctas < @as(u64, live_cus)) return false;
    if (live_cus == 0 and m_tokens < 128) return false;
    for (groups) |g| {
        switch (g) {
            .hi2v6 => |hm| {
                if (!canUseDirectDenseSoaFast(hm.desc, m_tokens, o_rank, o_grp_in)) return false;
            },
            else => return false,
        }
    }
    return true;
}

/// Widest K over a rank's FITQ2 dense projections (0 when it has none).
fn fitq2BytesEnabled() bool {
    return util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_BYTES") orelse "0") and
        util.env.parseBoolTrue(util.env.getSlice("HIX2_DS41_FITQ2_TILE_VERIFY") orelse "0");
}

fn denseFitq2MaxK(w: *const weights_mod.DeepSeek41Weights) u32 {
    var k: u32 = 0;
    const S = struct {
        fn upd(acc: *u32, m: ?weights_mod.Ds41Mat) void {
            if (m) |mm| if (mm == .fitq2) {
                acc.* = @max(acc.*, mm.fitq2.desc.k_cols);
            };
        }
    };
    for (w.layers) |*lay| {
        S.upd(&k, lay.wq_a);
        S.upd(&k, lay.wq_b);
        S.upd(&k, lay.wkv);
        S.upd(&k, lay.wo_b);
        for (lay.wo_a_groups) |g| S.upd(&k, g);
        S.upd(&k, lay.shared_w1);
        S.upd(&k, lay.shared_w3);
        S.upd(&k, lay.shared_w2);
        if (lay.compressor) |c| {
            S.upd(&k, c.wkv);
            S.upd(&k, c.wgate);
        }
        if (lay.indexer) |ix| {
            S.upd(&k, ix.wq_b);
            S.upd(&k, ix.weights_proj);
            S.upd(&k, ix.wk);
        }
    }
    return k;
}

fn denseFitq2ScratchBytes(m: usize, k: u32) usize {
    if (k == 0) return 0;
    const blocks = m * ((@as(usize, k) + 127) / 128);
    return m * k + 2 * blocks * 4 + 3 * 256 + 4096;
}

test "canBatchWoASoaFast gating" {
    var d = std.mem.zeroes(abi.Hix2Hi2V6Desc);
    d.flags = abi.HIX2_HI2V6_FLAG_SOA;
    d.blk_k = 0;
    d.uniform_cid = 6;
    const hm: weights_mod.Hi2MatrixGpu = .{
        .desc = d,
        .desc_va = 0x1000,
        .blob_bytes = 256,
    };
    const g2 = [_]weights_mod.Ds41Mat{ .{ .hi2v6 = hm }, .{ .hi2v6 = hm } };
    try std.testing.expect(canBatchWoASoaFast(&g2, 2048, 512, 2048, 72));
    try std.testing.expect(canBatchWoASoaFast(&g2, 64, 512, 2048, 8));
    try std.testing.expect(!canBatchWoASoaFast(g2[0..1], 2048, 512, 2048, 72));
    try std.testing.expect(!canBatchWoASoaFast(&g2, 32, 512, 2048, 72));
    // Reject plain8 (cid=23).
    var dp = d;
    dp.uniform_cid = 23;
    const g_mixed = [_]weights_mod.Ds41Mat{ .{ .hi2v6 = hm }, .{ .hi2v6 = .{ .desc = dp, .desc_va = 0x2000, .blob_bytes = 256 } } };
    try std.testing.expect(!canBatchWoASoaFast(&g_mixed, 2048, 512, 2048, 72));
}

pub fn canUseDirectDenseSoaFastBm64(desc: abi.Hix2Hi2V6Desc, m_tokens: u32, r: u32, k_cols: u32, live_cus: u32) bool {
    if (!canUseDirectDenseSoaFast(desc, m_tokens, r, k_cols)) return false;
    if (m_tokens < 48) return false;
    const ctas: u64 = @as(u64, (r + 127) / 128) * @as(u64, (m_tokens + 63) / 64);
    if (live_cus > 0) return ctas >= @as(u64, live_cus);
    return m_tokens >= 128;
}

test "canUseDirectDenseSoaFastBm64 gating" {
    var d = std.mem.zeroes(abi.Hix2Hi2V6Desc);
    d.flags = abi.HIX2_HI2V6_FLAG_SOA;
    d.blk_k = 0;
    d.uniform_cid = 6;

    // 72 CUs (V620): saturate on large dense prefill shapes, fall back to BM=32 on small grids.
    try std.testing.expect(canUseDirectDenseSoaFastBm64(d, 2048, 5120, 5120, 72));
    try std.testing.expect(canUseDirectDenseSoaFastBm64(d, 2048, 1536, 5120, 72));
    try std.testing.expect(canUseDirectDenseSoaFastBm64(d, 2048, 512, 5120, 72));
    try std.testing.expect(canUseDirectDenseSoaFastBm64(d, 128, 5120, 5120, 72));
    try std.testing.expect(canUseDirectDenseSoaFastBm64(d, 48, 10240, 5120, 72));
    try std.testing.expect(!canUseDirectDenseSoaFastBm64(d, 64, 5120, 5120, 72));
    try std.testing.expect(!canUseDirectDenseSoaFastBm64(d, 256, 1536, 5120, 72));
    try std.testing.expect(!canUseDirectDenseSoaFastBm64(d, 32, 10240, 5120, 72));

    // Unknown CU count defaults to m_tokens >= 128.
    try std.testing.expect(canUseDirectDenseSoaFastBm64(d, 128, 128, 64, 0));
    try std.testing.expect(!canUseDirectDenseSoaFastBm64(d, 127, 5120, 5120, 0));

    // Inherits base descriptor gating.
    d.uniform_cid = 23;
    try std.testing.expect(!canUseDirectDenseSoaFastBm64(d, 2048, 5120, 5120, 72));
}

test "canUseDirectDenseSoaFast gating" {
    var d = std.mem.zeroes(abi.Hix2Hi2V6Desc);
    d.flags = abi.HIX2_HI2V6_FLAG_SOA;
    d.blk_k = 0;

    for ([_]i32{ 1, 2, 5, 6, 17, 33 }) |cid| {
        d.uniform_cid = cid;
        try std.testing.expect(canUseDirectDenseSoaFast(d, 2048, 5120, 5120));
        try std.testing.expect(canUseDirectDenseSoaFast(d, 17, 128, 64));
    }

    // Disallowed CIDs (plain8, mixed, or unsupported CID).
    for ([_]i32{ -1, 0, 9, 18, 20, 23, 38, 63 }) |cid| {
        d.uniform_cid = cid;
        try std.testing.expect(!canUseDirectDenseSoaFast(d, 2048, 5120, 5120));
    }

    // Alignment, shape, and descriptor flags.
    d.uniform_cid = 6;
    try std.testing.expect(!canUseDirectDenseSoaFast(d, 16, 5120, 5120));
    try std.testing.expect(!canUseDirectDenseSoaFast(d, 2048, 64, 5120));
    try std.testing.expect(!canUseDirectDenseSoaFast(d, 2048, 5184, 5120));
    try std.testing.expect(!canUseDirectDenseSoaFast(d, 2048, 5120, 5152));
    d.blk_k = 64;
    try std.testing.expect(!canUseDirectDenseSoaFast(d, 2048, 5120, 5120));
    d.blk_k = 0;
    d.flags = abi.HIX2_HI2V6_FLAG_SOA | abi.HIX2_HI2V6_FLAG_HAS_CB3;
    try std.testing.expect(!canUseDirectDenseSoaFast(d, 2048, 5120, 5120));
    d.flags = 0;
    try std.testing.expect(!canUseDirectDenseSoaFast(d, 2048, 5120, 5120));
}

test "deepseek41 forwardBatchStep rejects multi-slot eager decode under enforce_zero_eager_decode" {
    var rn: Runner = undefined;
    rn.is_metal = false;
    rn.verify_logits_cap = 8;
    rn.rcfg = .{ .max_chunk = 16, .enforce_zero_eager_decode = true };
    rn.steer = null;
    rn.act_prog = null;
    rn.resid_capture = null;
    rn.expert_profile_sampler = null;
    var kv0: KvState = undefined;
    var kv1: KvState = undefined;
    const refs = [_]BatchSlotRef{
        .{ .kv = &kv0, .start_pos = 4, .ngram = null },
        .{ .kv = &kv1, .start_pos = 5, .ngram = null },
    };
    const toks = [_]u32{ 10, 20 };
    var greedy: [2]u32 = undefined;
    try std.testing.expectError(error.EagerDecodeForbidden, rn.forwardBatchStep(&refs, &toks, &greedy, false));
    // Mismatched tok_alphas length rejected before single-slot indexing or multi-slot control upload.
    try std.testing.expectError(error.InvalidArgs, rn.forwardBatchStepWithAlphas(refs[0..1], toks[0..1], greedy[0..1], false, &.{}));
    try std.testing.expectError(error.InvalidArgs, rn.forwardBatchStepWithAlphas(&refs, &toks, &greedy, false, &.{1.0}));
    try std.testing.expectError(error.InvalidArgs, rn.forwardBatchStepWithOptAlphas(refs[0..1], toks[0..1], greedy[0..1], false, &.{}));
    try std.testing.expectError(error.InvalidArgs, rn.forwardBatchStepWithOptAlphas(&refs, &toks, &greedy, false, &.{null}));
}

test "deepseek41 compressor verify backup uses rank-local rows through TP8" {
    var kv: KvState = undefined;
    kv.kv_stride_elems = 512;
    kv.max_verify_tokens = 9;
    for (0..8) |rank| {
        const base = 0x1000000 + rank * 0x100000;
        kv.ranks[rank].verify_comp_kv_va = base;
        kv.ranks[rank].verify_comp_gate_va = base + 0x80000;
    }
    kv.verify_comp_kv_va = kv.ranks[0].verify_comp_kv_va;
    kv.verify_comp_gate_va = kv.ranks[0].verify_comp_gate_va;
    for (0..8) |rank| {
        for (0..16) |owner| {
            const start = kv.verifyCompRow(rank, owner, 0);
            const expected = 0x1000000 + rank * 0x100000 + owner * 9 * 1024;
            try std.testing.expectEqual(expected, start.kv);
            try std.testing.expectEqual(expected + 0x80000, start.gate);
            for (0..9) |row| {
                const saved = kv.verifyCompRow(rank, owner, @intCast(row));
                try std.testing.expectEqual(start.kv + row * 1024, saved.kv);
                try std.testing.expectEqual(start.gate + row * 1024, saved.gate);
            }
        }
    }
}

test "deepseek41 GLP hook suppression, megakernel guard, and all 4 hook dispatch sites" {
    // 1. Fused mHC combine suppression matrix across all 4 hooks
    try std.testing.expect(shouldSuppressFusedMhcCombine(.hc_fold_pre_engram, true, false));
    try std.testing.expect(!shouldSuppressFusedMhcCombine(.hc_fold_pre_engram, true, true));
    try std.testing.expect(shouldSuppressFusedMhcCombine(.attn_out_pre_residual, true, false));
    try std.testing.expect(!shouldSuppressFusedMhcCombine(.attn_out_pre_residual, true, true));
    try std.testing.expect(!shouldSuppressFusedMhcCombine(.ffn_out_pre_residual, true, false));
    try std.testing.expect(shouldSuppressFusedMhcCombine(.ffn_out_pre_residual, true, true));
    try std.testing.expect(!shouldSuppressFusedMhcCombine(.residual_stream_post_layer, true, false));
    try std.testing.expect(!shouldSuppressFusedMhcCombine(.residual_stream_post_layer, true, true));
    try std.testing.expect(!shouldSuppressFusedMhcCombine(.hc_fold_pre_engram, false, false));
    try std.testing.expect(!shouldSuppressFusedMhcCombine(.ffn_out_pre_residual, false, true));

    // 2. isMegaEnabled suppresses megakernel whenever steer or act_prog is active
    var kv: KvState = undefined;
    kv.kv_ring_active = false;
    var w: weights_mod.DeepSeek41Weights = undefined;
    w.quant_mode = .hi2_v6;
    w.has_offloaded_moe = false;
    w.expert_pager = null;
    var rk: RankState = undefined;
    rk.w = &w;
    rk.engram_fitq2 = null;
    rk.fitq2_expert_forward = null;
    rk.dense_fitq2 = null;
    var ranks = [_]RankState{rk};
    var rn: Runner = undefined;
    rn.is_metal = false;
    rn.mega_mode = .on;
    rn.ranks = ranks[0..];
    rn.steer = null;
    rn.act_prog = null;
    rn.resid_capture = null;
    rn.expert_profile_sampler = null;
    try std.testing.expect(rn.isMegaEnabled(&kv));
    var mega_st: DeepSeek41SteerRuntime = undefined;
    mega_st.plan.enabled = false;
    rn.steer = mega_st;
    try std.testing.expect(rn.isMegaEnabled(&kv)); // disabled GLP plan does not suppress megakernel
    rn.steer.?.plan.enabled = true;
    try std.testing.expect(!rn.isMegaEnabled(&kv));
    rn.steer = null;
    const dummy_ap: DeepSeek41ActProgRuntime = undefined;
    rn.act_prog = dummy_ap;
    try std.testing.expect(!rn.isMegaEnabled(&kv));

    // 3. Mock-HAL dispatch test across all 4 GLP hooks + width checks (delta_va single-row vs res_va HC)
    const SubmitRec = struct {
        va: u64,
        hc_count: u32,
        stream_conv: u32,
        layer: u32,
        dtype_id: u64,
    };
    const MockHal = struct {
        alloc_va: u64 = 0x4000_0000,
        recs: std.ArrayListUnmanaged(SubmitRec) = .empty,
        alloc: std.mem.Allocator,

        fn get(ctx: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ctx));
        }
        fn allocMem(ctx: *anyopaque, dev_idx: u32, size: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self = get(ctx);
            const buf = self.alloc.alloc(u8, size) catch return error.OutOfMemory;
            @memset(buf, 0);
            const va = self.alloc_va;
            self.alloc_va += std.mem.alignForward(u64, @max(size, 4096), 4096);
            return .{
                .va = va,
                .size = size,
                .handle = @intFromPtr(buf.ptr),
                .host_ptr = buf.ptr,
                .kind = kind,
                .dev_idx = dev_idx,
            };
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const self = get(ctx);
            const ptr: [*]u8 = @ptrFromInt(buf.handle);
            self.alloc.free(ptr[0..@intCast(buf.size)]);
        }
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn submitKernelEx(
            ctx: *anyopaque,
            _: hal.QueueHandle,
            desc: hal.KernelDesc,
            _: [3]u32,
            _: [3]u32,
            _: u32,
            kernarg: []const u8,
            _: ?*hal.Signal,
            _: hal.DispatchOpts,
        ) hal.Error!void {
            const self = get(ctx);
            std.debug.assert(kernarg.len == @sizeOf(abi.Hix2GlpArgs));
            const args = std.mem.bytesToValue(abi.Hix2GlpArgs, kernarg[0..@sizeOf(abi.Hix2GlpArgs)]);
            self.recs.append(self.alloc, .{
                .va = args.x_io_va,
                .hc_count = args.hc_count,
                .stream_conv = args.stream_conv,
                .layer = args.layer_idx,
                .dtype_id = desc.symbol_ptr,
            }) catch return error.OutOfMemory;
        }
    };

    const alloc = std.testing.allocator;
    var mock = MockHal{ .alloc = alloc };
    defer mock.recs.deinit(alloc);
    var vtable: hal.DeviceHAL.VTable = undefined;
    vtable.allocMem = MockHal.allocMem;
    vtable.freeMem = MockHal.freeMem;
    vtable.copyH2D = MockHal.copyH2D;
    vtable.submitKernelEx = MockHal.submitKernelEx;
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &vtable };
    const mk_kern = struct {
        fn k(id: u64) hal.KernelDesc {
            return .{
                .module_idx = 0,
                .symbol_ptr = id,
                .kernarg_size = @sizeOf(abi.Hix2GlpArgs),
                .group_segment_size = 0,
                .private_segment_size = 0,
                .hidden_offset = null,
            };
        }
    }.k;
    const glp_k = glp_runtime.GlpKernels{
        .add_f16 = mk_kern(1),
        .add_f32 = mk_kern(2),
        .add_bf16 = mk_kern(3),
        .project_f16 = mk_kern(4),
        .project_f32 = mk_kern(5),
        .project_bf16 = mk_kern(6),
        .basis_f16 = mk_kern(7),
        .basis_f32 = mk_kern(8),
        .basis_bf16 = mk_kern(9),
        .act_prog_f16 = mk_kern(10),
        .act_prog_f32 = mk_kern(11),
        .act_prog_bf16 = mk_kern(12),
    };

    const hooks = [_]glp.HookPoint{
        .hc_fold_pre_engram,
        .residual_stream_post_layer,
        .attn_out_pre_residual,
        .ffn_out_pre_residual,
    };
    for (hooks) |hook| {
        mock.recs.clearRetainingCapacity();
        var active_layers = [_]bool{ false, true };
        var dirs = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.6, 0.8, 0.0, 0.0 };
        var scales = [_]f32{ 1.0, 1.0 };
        var plan = glp.SteeringPlan{
            .allocator = alloc,
            .spec_version = 4,
            .mode = .project,
            .hook_point = hook,
            .clamp = .none,
            .stream_conv = .mean,
            .derived_at = null,
            .content_sha256 = null,
            .probe_sha256 = null,
            .computed_payload_sha256 = @splat(0),
            .static_salt_digest = @splat(0x42),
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
        const rt_rank = try glp_runtime.GlpRuntime.initEx(alloc, dev, 0, glp_k, &plan, 8, .host_pinned);
        var host_alphas: [8]f32 = @splat(1.0);
        var st = DeepSeek41SteerRuntime{
            .allocator = alloc,
            .plan = plan,
            .default_alpha = 1.0,
            .host_tok_alphas = &host_alphas,
            .tp_world = 1,
        };
        st.ranks[0] = rt_rank;
        st.allocated_ranks[0] = true;
        defer {
            st.ranks[0].deinit();
            st.allocated_ranks[0] = false;
        }

        // Alpha=0.0 matches unsteered salt 0; alpha!=0.0 produces distinct non-zero salts.
        try std.testing.expectEqual(@as(u128, 0), st.cacheSalt(0.0, null));
        const s1 = st.cacheSalt(1.0, null);
        const s2 = st.cacheSalt(2.0, null);
        try std.testing.expect(s1 != 0);
        try std.testing.expect(s2 != 0);
        try std.testing.expect(s1 != s2);

        ranks[0].q = .{ .dev_idx = 0, .idx = 0 };
        ranks[0].delta_va = 0xAAA0;
        ranks[0].res_va = 0xBBB0;
        rn.steer = st;
        defer rn.steer = null;
        rn.act_prog = null;

        var ctx = SteerStepCtx{
            .active = true,
            .glp_active = true,
            .glp_hook = hook,
        };
        ctx.glp_ctxs[0] = try rn.steer.?.ranks[0].prepareStepUniform(4, 1.0, null);

        // Inactive layer 0 must never fire.
        try rn.submitSteerSite(null, 0, ctx, .attn_sub_out, 0, 4);
        try rn.submitSteerSite(null, 0, ctx, .ffn_sub_out, 0, 4);
        try rn.submitSteerSite(null, 0, ctx, .post_layer, 0, 4);
        try std.testing.expectEqual(@as(usize, 0), mock.recs.items.len);

        // Active layer 1 fires exact hook site(s) and widths.
        try rn.submitSteerSite(null, 0, ctx, .attn_sub_out, 1, 4);
        try rn.submitSteerSite(null, 0, ctx, .ffn_sub_out, 1, 4);
        try rn.submitSteerSite(null, 0, ctx, .post_layer, 1, 4);

        switch (hook) {
            .hc_fold_pre_engram => {
                try std.testing.expectEqual(@as(usize, 2), mock.recs.items.len);
                // Companion attention writer: delta_va, F16, single-row
                try std.testing.expectEqual(@as(u64, 0xAAA0), mock.recs.items[0].va);
                try std.testing.expectEqual(@as(u32, 1), mock.recs.items[0].hc_count);
                try std.testing.expectEqual(@as(u64, 4), mock.recs.items[0].dtype_id); // project_f16
                // Post-fold stream: res_va, F32, 4 streams
                try std.testing.expectEqual(@as(u64, 0xBBB0), mock.recs.items[1].va);
                try std.testing.expectEqual(@as(u32, 4), mock.recs.items[1].hc_count);
                try std.testing.expectEqual(@as(u64, 5), mock.recs.items[1].dtype_id); // project_f32
            },
            .residual_stream_post_layer => {
                try std.testing.expectEqual(@as(usize, 1), mock.recs.items.len);
                try std.testing.expectEqual(@as(u64, 0xBBB0), mock.recs.items[0].va);
                try std.testing.expectEqual(@as(u32, 4), mock.recs.items[0].hc_count);
                try std.testing.expectEqual(@as(u64, 5), mock.recs.items[0].dtype_id);
            },
            .attn_out_pre_residual, .ffn_out_pre_residual => {
                try std.testing.expectEqual(@as(usize, 1), mock.recs.items.len);
                try std.testing.expectEqual(@as(u64, 0xAAA0), mock.recs.items[0].va);
                try std.testing.expectEqual(@as(u32, 1), mock.recs.items[0].hc_count);
                try std.testing.expectEqual(@as(u64, 4), mock.recs.items[0].dtype_id);
            },
        }
    }

    // 4. Patch separation: GLP and ASP replay patches keep distinct alpha/mask VAs.
    var dg = DecodeParityGraph{};
    dg.n_ranks = 1;
    defer dg.deinit(alloc);
    var ka_bytes: [256]u8 = @splat(0);
    var seg: aql_graph.AqlGraph = undefined;
    seg.kernarg_buf = .{ .va = 0, .size = ka_bytes.len, .handle = 0, .host_ptr = &ka_bytes, .kind = .host_pinned, .dev_idx = 0 };
    dg.ranks[0].segs[0] = seg;
    defer dg.ranks[0].segs[0] = null; // static stack kernarg_buf; avoid freeMem
    try dg.ranks[0].steer_patches.append(alloc, .{
        .seg_idx = 0,
        .ka_off = 0,
        .alphas_off = @offsetOf(abi.Hix2GlpArgs, "tok_alphas_va"),
        .masks_off = @offsetOf(abi.Hix2GlpArgs, "tok_layer_masks_va"),
        .is_act_prog = false,
    });
    try dg.ranks[0].steer_patches.append(alloc, .{
        .seg_idx = 0,
        .ka_off = 128,
        .alphas_off = @offsetOf(glp_runtime.ActProgArgs, "tok_alphas_va"),
        .masks_off = @offsetOf(glp_runtime.ActProgArgs, "tok_layer_masks_va"),
        .is_act_prog = true,
    });
    var dual_ctx = SteerStepCtx{ .active = true, .glp_active = true, .act_prog_active = true };
    dual_ctx.glp_ctxs[0] = .{ .alphas_va = 0x1111, .masks_va = 0x2222 };
    dual_ctx.act_prog_ctxs[0] = .{ .alphas_va = 0x3333, .masks_va = 0x4444 };
    rn.patchDecodeGraphSteer(&dg, 5, dual_ctx);
    try std.testing.expectEqual(@as(u64, 0x1111), std.mem.readInt(u64, ka_bytes[@offsetOf(abi.Hix2GlpArgs, "tok_alphas_va")..][0..8], .little));
    try std.testing.expectEqual(@as(u64, 0x2222), std.mem.readInt(u64, ka_bytes[@offsetOf(abi.Hix2GlpArgs, "tok_layer_masks_va")..][0..8], .little));
    try std.testing.expectEqual(@as(u64, 0x3333), std.mem.readInt(u64, ka_bytes[128 + @offsetOf(glp_runtime.ActProgArgs, "tok_alphas_va") ..][0..8], .little));
    try std.testing.expectEqual(@as(u64, 0x4444), std.mem.readInt(u64, ka_bytes[128 + @offsetOf(glp_runtime.ActProgArgs, "tok_layer_masks_va") ..][0..8], .little));

    // 5. ASP width/stream validation rejects mismatched hidden_size, mismatched hc_count, and concat on companion hooks before upload.
    var asp_mc = ds41_cfg.defaultModelConfig();
    asp_mc.hidden_size = 4;
    asp_mc.hc_count = 4;
    var ok_insts = [_]glp.ActProgInst{.{ .opcode = @backingInt(glp.ActProgOpcode.norm_preserve) }};
    var bad_prog = glp.ActProg{
        .allocator = alloc,
        .insts = &ok_insts,
        .vecs = &.{},
        .n_vecs = 0,
        .hidden_size = 8, // wrong width for non-concat
        .hc_count = 4,
        .stream_conv = .mean,
        .flags = 0,
    };
    try std.testing.expectError(error.ActProgInvalidHiddenSize, DeepSeek41ActProgRuntime.validateForModel(&asp_mc, &bad_prog, .hc_fold_pre_engram));
    bad_prog.hidden_size = 4;
    bad_prog.hc_count = 2; // mismatched hc_count
    try std.testing.expectError(error.ActProgInvalidHiddenSize, DeepSeek41ActProgRuntime.validateForModel(&asp_mc, &bad_prog, .residual_stream_post_layer));
    bad_prog.stream_conv = .single;
    try std.testing.expectError(error.ActProgInvalidHiddenSize, DeepSeek41ActProgRuntime.validateForModel(&asp_mc, &bad_prog, .residual_stream_post_layer));
    try std.testing.expectError(error.ActProgInvalidHiddenSize, DeepSeek41ActProgRuntime.validateForModel(&asp_mc, &bad_prog, .hc_fold_pre_engram));
    bad_prog.stream_conv = .mean;
    bad_prog.hc_count = 4;
    try DeepSeek41ActProgRuntime.validateForModel(&asp_mc, &bad_prog, .hc_fold_pre_engram);
    bad_prog.stream_conv = .concat;
    bad_prog.hidden_size = 16;
    try std.testing.expectError(error.GlpCannotArmCompanionWriter, DeepSeek41ActProgRuntime.validateForModel(&asp_mc, &bad_prog, .hc_fold_pre_engram));
    try std.testing.expectError(error.GlpCannotArmCompanionWriter, DeepSeek41ActProgRuntime.validateForModel(&asp_mc, &bad_prog, .attn_out_pre_residual));
    try DeepSeek41ActProgRuntime.validateForModel(&asp_mc, &bad_prog, .residual_stream_post_layer);

    // 6. Disabled GLP plan (enabled=false) never activates hooks or suppresses fused mHC paths.
    var dis_layers = [_]bool{ true, true };
    var dis_st: DeepSeek41SteerRuntime = undefined;
    dis_st.plan.enabled = false;
    dis_st.plan.hook_point = .hc_fold_pre_engram;
    dis_st.plan.layer_active = &dis_layers;
    try std.testing.expect(!dis_st.isLayerActive(1));
    var dis_steer_opt: ?DeepSeek41SteerRuntime = dis_st;
    const no_ap_opt: ?DeepSeek41ActProgRuntime = null;
    const dis_ctx = SteerStepCtx{ .active = true, .glp_active = true, .glp_hook = .hc_fold_pre_engram };
    try std.testing.expect(!dis_ctx.wantsAttnHook(&dis_steer_opt, &no_ap_opt, 1));
    try std.testing.expect(!dis_ctx.wantsFfnHook(&dis_steer_opt, &no_ap_opt, 1));
    try std.testing.expect(!dis_ctx.wantsPostLayerHook(&dis_steer_opt, &no_ap_opt, 1));
    dis_steer_opt.?.plan.hook_point = .ffn_out_pre_residual;
    try std.testing.expect(!dis_ctx.wantsFfnHook(&dis_steer_opt, &no_ap_opt, 1));
    dis_steer_opt.?.plan.enabled = true;
    try std.testing.expect(dis_ctx.wantsFfnHook(&dis_steer_opt, &no_ap_opt, 1));

    // 7. Zero effective alpha skips steering & fused-path suppression for non-v5 GLP and ASP without ALLOW_ZERO_ALPHA
    //    on eager steps, while graph capture/replay (allow_skip_zero=false) keeps hooks armed for dynamic alpha replays.
    dis_steer_opt.?.plan.mode = .project;
    try std.testing.expect(!dis_steer_opt.?.activeForAlpha(0.0));
    try std.testing.expect(dis_steer_opt.?.activeForAlpha(1.0));
    dis_steer_opt.?.plan.mode = .basis; // v5
    try std.testing.expect(dis_steer_opt.?.activeForAlpha(0.0));
    dis_steer_opt.?.plan.mode = .project;
    var ap_mock: DeepSeek41ActProgRuntime = undefined;
    ap_mock.ranks[0].flags = 0;
    try std.testing.expect(!ap_mock.activeForAlpha(0.0));
    try std.testing.expect(ap_mock.activeForAlpha(0.5));
    ap_mock.ranks[0].flags = abi.HIX2_ACT_PROG_ARG_FLAG_ALLOW_ZERO_ALPHA;
    try std.testing.expect(ap_mock.activeForAlpha(0.0));
    // Verify prepareSteerUniform(allow_skip_zero=true) skips non-v5 alpha=0.0 completely.
    var z_dirs = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    var z_scales = [_]f32{1.0};
    var z_active = [_]bool{true};
    var z_plan = glp.SteeringPlan{
        .allocator = alloc,
        .spec_version = 4,
        .mode = .project,
        .hook_point = .ffn_out_pre_residual,
        .clamp = .none,
        .stream_conv = .single,
        .derived_at = null,
        .content_sha256 = null,
        .probe_sha256 = null,
        .computed_payload_sha256 = @splat(0),
        .static_salt_digest = @splat(0),
        .alpha_default = 0.0,
        .clamp_tau_default = 0.0,
        .rank = 1,
        .orthonormal = true,
        .has_probes = false,
        .has_biases = false,
        .has_taus = false,
        .num_layers = 1,
        .hidden_size = 4,
        .model_hidden_size = 4,
        .hc_count = 1,
        .dirs_f32 = &z_dirs,
        .probes_f32 = &.{},
        .dir_layer_scales = &z_scales,
        .dir_layer_biases = &.{},
        .dir_layer_taus = &.{},
        .layer_active = &z_active,
        .layer_mask_words = .{ 1, 0 },
        .warnings = &.{},
    };
    const z_rt = try glp_runtime.GlpRuntime.initEx(alloc, dev, 0, glp_k, &z_plan, 4, .host_pinned);
    var z_alphas: [4]f32 = @splat(0.0);
    var z_st = DeepSeek41SteerRuntime{
        .allocator = alloc,
        .plan = z_plan,
        .default_alpha = 0.0,
        .host_tok_alphas = &z_alphas,
        .tp_world = 1,
    };
    z_st.ranks[0] = z_rt;
    z_st.allocated_ranks[0] = true;
    defer {
        z_st.ranks[0].deinit();
        z_st.allocated_ranks[0] = false;
    }
    rn.steer = z_st;
    defer rn.steer = null;
    rn.act_prog = null;
    const eager_zero = try rn.prepareSteerUniform(2, 0.0, true);
    try std.testing.expect(!eager_zero.active);
    try std.testing.expect(!eager_zero.wantsFfnHook(&rn.steer, &rn.act_prog, 0));
    const graph_zero = try rn.prepareSteerUniform(2, 0.0, false);
    try std.testing.expect(graph_zero.active);
    try std.testing.expect(graph_zero.wantsFfnHook(&rn.steer, &rn.act_prog, 0));
    const batch_zero = try rn.prepareSteerSlices(&.{ 0.0, 0.0 });
    try std.testing.expect(!batch_zero.active);
    const batch_nz = try rn.prepareSteerSlices(&.{ 0.0, 1.0 });
    try std.testing.expect(batch_nz.active);
}

test "deepseek41 writeResidCaptureExclusive skips existing files without overwriting" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/caps", .{tmp.sub_path});
    defer alloc.free(dir_path);
    try std.Io.Dir.cwd().createDirPath(io, dir_path);

    var seq0: u64 = 0;
    const s0, const p0 = try Runner.writeResidCaptureExclusive(alloc, io, dir_path, &seq0, "first");
    defer alloc.free(p0);
    try std.testing.expectEqual(@as(u64, 0), s0);
    try std.testing.expectEqual(@as(u64, 1), seq0);

    // Simulate server restart resetting seq to 0 on the same directory.
    var seq1: u64 = 0;
    const s1, const p1 = try Runner.writeResidCaptureExclusive(alloc, io, dir_path, &seq1, "second");
    defer alloc.free(p1);
    try std.testing.expectEqual(@as(u64, 1), s1);
    try std.testing.expectEqual(@as(u64, 2), seq1);

    const got0 = try std.Io.Dir.cwd().readFileAlloc(io, p0, alloc, .limited(64));
    defer alloc.free(got0);
    const got1 = try std.Io.Dir.cwd().readFileAlloc(io, p1, alloc, .limited(64));
    defer alloc.free(got1);
    try std.testing.expectEqualStrings("first", got0);
    try std.testing.expectEqualStrings("second", got1);
}

test "RunnerConfig span scratch sizing and sub-chunk partitioning" {
    var mc = model_config.ModelConfig{};
    mc.hidden_size = 5120;
    mc.hc_count = 4;
    mc.num_experts_per_tok = 6;
    try std.testing.expectEqual(@as(usize, 0), Runner.estimateSpanScratchBytes(&mc, 2048, 0));
    try std.testing.expectEqual(@as(usize, 0), Runner.estimateSpanScratchBytes(&mc, 2048, 1));
    const b4 = Runner.estimateSpanScratchBytes(&mc, 2048, 4);
    const b8 = Runner.estimateSpanScratchBytes(&mc, 2048, 8);
    // ~642 MiB at span=4, ~1284 MiB at span=8 (includes span_gates + span_prev_gates + eids + eweights + ids).
    try std.testing.expect(b4 > 640 * 1024 * 1024 and b4 < 660 * 1024 * 1024);
    try std.testing.expect(b8 > 1280 * 1024 * 1024 and b8 < 1320 * 1024 * 1024);

    const r0 = Runner.computeSpanSubChunkRange(7000, 2048, 0);
    const r3 = Runner.computeSpanSubChunkRange(7000, 2048, 3);
    const r4 = Runner.computeSpanSubChunkRange(7000, 2048, 4);
    try std.testing.expectEqual(@as(usize, 0), r0.start);
    try std.testing.expectEqual(@as(usize, 2048), r0.len);
    try std.testing.expectEqual(@as(usize, 6144), r3.start);
    try std.testing.expectEqual(@as(usize, 856), r3.len);
    try std.testing.expectEqual(@as(usize, 0), r4.len);
    // Slot-0 aliasing requires 256-byte aligned per-slot strides for non-overlapping sub-chunks.
    try std.testing.expectEqual(@as(usize, 0), Runner.spanSubBytes(2048, 24) % 256);
    try std.testing.expectEqual(@as(usize, 0), Runner.spanSubBytes(2001, 96) % 256);
    try std.testing.expect(Runner.spanSubBytes(2001, 96) >= 2001 * 96);
}

test "HI2-KV DSv4.1 MLA geometry guards, row strides, and 262K VRAM savings" {
    try std.testing.expect(isMlaRkvSupported(.hi2_8b, 512, 64));
    try std.testing.expect(isMlaRkvSupported(.hi2_6b, 512, 64));
    try std.testing.expect(isMlaRkvSupported(.hi2_5b, 512, 64));
    try std.testing.expect(isMlaRkvSupported(.hi2_4b, 512, 64));
    try std.testing.expect(isMlaRkvSupported(.hi4_kv, 512, 64));
    try std.testing.expect(isMlaRkvSupported(.fp8_e4m3, 512, 64));
    try std.testing.expect(isMlaRkvSupported(.fp8_e5m2, 512, 64));
    try std.testing.expect(!isMlaRkvSupported(.fp8_e4m3, 512, 32));
    try std.testing.expect(!isMlaRkvSupported(.hi4_kv, 512, 192));
    try std.testing.expect(!isMlaRkvSupported(.fp16, 512, 64));
    try std.testing.expect(!isMlaRkvSupported(.int8_per32, 512, 64));
    // c_dim must be multiple of 64, rope_dim multiple of 32
    try std.testing.expect(!isMlaRkvSupported(.hi2_6b, 512, 32));
    try std.testing.expect(!isMlaRkvSupported(.hi2_6b, 512, 16));

    try std.testing.expectEqual(@as(u32, 1024), kvMainRowBytesForMode(512, 64, .fp16, false));
    try std.testing.expectEqual(@as(u32, 576), kvMainRowBytesForMode(512, 64, .int8_per32, true));
    try std.testing.expectEqual(@as(u32, 608), kvMainRowBytesForMode(512, 64, .hi2_8b, false));
    try std.testing.expectEqual(@as(u32, 496), kvMainRowBytesForMode(512, 64, .hi2_6b, false));
    try std.testing.expectEqual(@as(u32, 448), kvMainRowBytesForMode(512, 64, .hi2_5b, false));
    try std.testing.expectEqual(@as(u32, 384), kvMainRowBytesForMode(512, 64, .hi2_4b, false));
    try std.testing.expectEqual(@as(u32, 528), kvMainRowBytesForMode(512, 64, .fp8_e4m3, false));
    try std.testing.expectEqual(@as(u32, 512), kvMainRowBytesForMode(512, 64, .fp8_e5m2, false));

    var rkv = RankKvState{
        .arena = undefined,
        .window_va = 0,
        .main_kv_vas = @splat(0),
        .index_k_vas = @splat(0),
        .partial_kv_vas = @splat(0),
        .partial_gate_vas = @splat(0),
        .window_backup_va = 0,
        .verify_comp_kv_va = 0,
        .verify_comp_gate_va = 0,
        .owner_ratios = @splat(1),
        .main_kv_is_rkv = true,
    };
    try std.testing.expect(rkv.usesMainKvStage());
    rkv.main_kv_is_rkv = false;
    try std.testing.expect(!rkv.usesMainKvStage());
    rkv.main_kv_is_i8 = true;
    try std.testing.expect(rkv.usesMainKvStage());

    var mc = ds41_cfg.defaultModelConfig();
    mc.head_dim = 512;
    mc.qk_rope_head_dim = 64;
    const spec = arch_spec.specFor(.gfx1030);
    const est_fp16 = KvState.estimateArenaBytesForArch(&mc, .{ .max_seq_len = 262_144, .kv_mode = .fp16 }, spec, .kfd_aql);
    const est_i8 = KvState.estimateArenaBytesForArch(&mc, .{ .max_seq_len = 262_144, .kv_i8 = true, .kv_mode = .int8_per32 }, spec, .kfd_aql);
    const est_6b = KvState.estimateArenaBytesForArch(&mc, .{ .max_seq_len = 262_144, .kv_mode = .hi2_6b }, spec, .kfd_aql);
    const est_5b = KvState.estimateArenaBytesForArch(&mc, .{ .max_seq_len = 262_144, .kv_mode = .hi2_5b }, spec, .kfd_aql);
    const est_4b = KvState.estimateArenaBytesForArch(&mc, .{ .max_seq_len = 262_144, .kv_mode = .hi2_4b }, spec, .kfd_aql);
    try std.testing.expect(est_4b < est_5b);
    try std.testing.expect(est_5b < est_6b);
    try std.testing.expect(est_6b < est_i8);
    try std.testing.expect(est_i8 < est_fp16);
}

test "joint verify rejects cross-slot aliases and noncontiguous segments" {
    var kv: [2]KvState = undefined;
    var ng: [2]engram_mod.NgramHashState = undefined;
    var rows: [4]BatchSlotRef = undefined;
    for (0..2) |i| {
        kv[i].max_verify_tokens = 9;
        kv[i].window_cap = 128;
        for (0..2) |j| rows[i * 2 + j] = .{ .kv = &kv[i], .ngram = &ng[i], .verify_rows = if (j == 0) 2 else 0, .start_pos = @intCast(128 + i * 65 + j) };
    }
    try Runner.validateJointStorage(&rows);
    try std.testing.expectError(error.InvalidArgs, Runner.validateJointStorage(rows[0..3]));
    rows[3].start_pos += 1;
    try std.testing.expectError(error.InvalidArgs, Runner.validateJointStorage(&rows));
    rows[3].start_pos -= 1;
    rows[3].ngram = &ng[0];
    try std.testing.expectError(error.InvalidArgs, Runner.validateJointStorage(&rows));
    rows[3].ngram = &ng[1];
    rows[2].kv = &kv[0];
    rows[3].kv = &kv[0];
    try std.testing.expectError(error.InvalidArgs, Runner.validateJointStorage(&rows));
}

test "joint verify rejects truncated 16-row segments and aliases" {
    var kv: [4]KvState = undefined;
    var ng: [4]engram_mod.NgramHashState = undefined;
    var rows: [16]BatchSlotRef = undefined;
    for (0..4) |i| {
        kv[i].max_verify_tokens = 9;
        kv[i].window_cap = 128;
        for (0..4) |j| rows[i * 4 + j] = .{ .kv = &kv[i], .ngram = &ng[i], .verify_rows = if (j == 0) 4 else 0, .start_pos = @intCast(128 + i * 65 + j) };
    }
    try Runner.validateJointStorage(&rows);
    try std.testing.expectError(error.InvalidArgs, Runner.validateJointStorage(rows[0..15]));
    for (rows[12..]) |*row| row.ngram = &ng[2];
    try std.testing.expectError(error.InvalidArgs, Runner.validateJointStorage(&rows));
}

test "joint verify rejects truncated 24-row segments and aliases" {
    var kv: [4]KvState = undefined;
    var ng: [4]engram_mod.NgramHashState = undefined;
    var rows: [24]BatchSlotRef = undefined;
    for (0..4) |i| {
        kv[i].max_verify_tokens = 9;
        kv[i].window_cap = 128;
        for (0..6) |j| rows[i * 6 + j] = .{ .kv = &kv[i], .ngram = &ng[i], .verify_rows = if (j == 0) 6 else 0, .start_pos = @intCast(128 + i * 65 + j) };
    }
    try Runner.validateJointStorage(&rows);
    try std.testing.expectError(error.InvalidArgs, Runner.validateJointStorage(rows[0..23]));
    for (rows[18..]) |*row| row.ngram = &ng[2];
    try std.testing.expectError(error.InvalidArgs, Runner.validateJointStorage(&rows));
}

test "FITQ2 shared tails enforce separate state and the TP4 memory ceiling" {
    const t = std.testing;
    var kv: [4]KvState = undefined;
    var ng: [4]engram_mod.NgramHashState = undefined;
    const toks: [4096]u32 = @splat(0);
    var inputs: [4]Runner.TailInput = undefined;
    for (&inputs, 0..) |*in, i| in.* = .{ .kv = &kv[i], .ngram = &ng[i], .pos = 61440, .tokens = toks[0..3563] };
    try t.expect(Runner.tailBudget(inputs[0..1], 73728) == null);
    try t.expect(Runner.tailBudget(inputs[0..2], 262144) != null);
    try t.expect(Runner.tailBudget(&inputs, 262144).? == Runner.TailStore.bytes(3563));
    try t.expectEqual(3 * Runner.TailStore.bytes(3563), Runner.tailBudget(&inputs, 73728).?);
    for (&inputs) |*in| in.tokens = &toks;
    try t.expect(Runner.tailBudget(&inputs, 73728) != null);
    inputs[1].tokens = toks[0..2687];
    try t.expect(Runner.tailBudget(inputs[0..2], 73728) == null);
    inputs[1].tokens = toks[0..2688];
    try t.expect(Runner.tailBudget(inputs[0..2], 73728) != null);
    inputs[1].ngram = &ng[0];
    try t.expect(Runner.tailBudget(inputs[0..2], 73728) == null);
    inputs[1].ngram = &ng[1];
    inputs[1].kv = &kv[0];
    try t.expect(Runner.tailBudget(inputs[0..2], 73728) == null);
}

test "FITQ2 shared tails keep the same end rows across tap captures" {
    for (2688..4097) |rows| {
        for (37..40) |li| {
            const skip = taperDrop(@intCast(rows), li);
            try std.testing.expect(skip + 256 <= rows);
            for (0..4) |lane| try std.testing.expect(lane * 256 + 256 <= rows);
        }
    }
}

test "FITQ2 shared tails keep candidate rows disjoint through taper and bound borrowed scratch" {
    const t = std.testing;
    try t.expect(2 * Runner.TailStore.bytes(4096) < 704 * 1024 * 1024);
    try t.expect(4096 * 73728 < 320 * 1024 * 1024);
    for (2688..4097) |rows| {
        const m: u32 = @intCast(rows);
        for (0..4) |rank| {
            const shard = computeIdxTokenShard(m, 4, rank);
            for (0..4) |lane| {
                const part = Runner.TailPass{ .lane = lane, .layer = 20, .last = lane == 3, .rows = m };
                const start = try Runner.tailCandidateRow(part, rank, shard.m_start, shard.m_loc);
                try t.expectEqual(lane * 1024, start);
                try t.expectError(error.InvalidArgs, Runner.tailCandidateRow(part, rank, shard.m_start, shard.m_loc + 1));
                for ([_]usize{ 24, 28, 32, 36 }) |li| {
                    const drop = taperDrop(m, li);
                    const cut = TaperShard.cut(shard, drop);
                    if (cut.count == 0) continue;
                    const idx = try Runner.tailCandidateRow(part, rank, cut.local_start + drop, cut.count);
                    try t.expectEqual(start + cut.skip, idx);
                    try t.expect(idx + cut.count <= (lane + 1) * 1024);
                }
            }
        }
    }
}

test "FITQ2 mixed continuation is tied to the same slot, position and chunk" {
    var state: Runner.MixedTail = .{ .rows = 896, .pos = 128384, .window = 1024 };
    const t = std.testing;
    try t.expect(!state.matches(128384, 896, 1024));
    state.count = 4;
    try t.expect(state.matches(128384, 896, 1024));
    try t.expect(!state.matches(128384, 895, 1024));
    try t.expect(!state.matches(128385, 896, 1024));
    try t.expect(!state.matches(128384, 896, 2048));
    try t.expect(Runner.TailStore.bytes(896) < 73 * 1024 * 1024);
}

test "FITQ2 mixed tail bindings preserve decode scratch on all four ranks" {
    const t = std.testing;
    var ranks: [4]RankState = undefined;
    var state: Runner.MixedTail = .{ .rows = 896, .pos = 128384, .window = 1024, .count = 4 };
    for (&ranks, 0..) |*rk, i| {
        const old = Runner.TailStore{ .res = i + 10, .prev = i + 20, .selected = @splat(i + 30) };
        old.bind(rk);
        state.stores[i] = .{ .res = i + 40, .prev = i + 50, .selected = @splat(i + 60) };
    }
    for (0..2) |_| {
        state.swap(&ranks);
        for (&ranks, 0..) |*rk, i| {
            try t.expectEqual(i + 40, rk.res_va);
            try t.expectEqual(i + 50, rk.prev_gates_va);
            for (rk.selected_slots) |s| try t.expectEqual(i + 60, s);
        }
        state.swap(&ranks);
        for (&ranks, 0..) |*rk, i| {
            try t.expectEqual(i + 10, rk.res_va);
            try t.expectEqual(i + 20, rk.prev_gates_va);
            for (rk.selected_slots) |s| try t.expectEqual(i + 30, s);
        }
    }
}

test "deepseek41 FITQ2 shortened prompt preserves every live window row" {
    for ([_]u32{ 1, 127, 128, 129, 255, 256, 896, 2334, 4095, 4096 }) |count| {
        for ([_]u32{ 0, 1, 127, 128, 4096, 53249, 250001 }) |pos| {
            const w = Runner.lastWindow(128, 512, pos, count, 0x123400000, 0x987600000);
            var expected: [128]u64 = @splat(0);
            var actual: [128]u64 = @splat(0);
            for (0..count) |i| expected[(pos + i) % 128] = 0x123400000 + i * 1024;
            for (0..w.m_tokens) |i| actual[(w.start_pos + i) % w.window_cap] = w.kv_va + i * 1024;
            try std.testing.expectEqualDeep(expected, actual);
            try std.testing.expectEqual(@as(u64, 0x987600000), w.window_va);
            try std.testing.expectEqual(pos + count, w.start_pos + w.m_tokens);
        }
    }
}

test "deepseek41 FITQ2 dual Engram tables publish independent projections and errors" {
    const fitq2 = @import("../../loader/fitq2.zig");
    const t = std.testing;
    const allocator = t.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(dir);
    const rows = 2;
    const width = 256;
    const spec = comptime fitq2.Code.fq6.spec();
    const row_bytes = 4 * @as(usize, spec.W);
    const stream_bytes = rows * row_bytes;
    const data_offset = 8;
    var bytes: [data_offset + stream_bytes + rows * 2]u8 = @splat(0);
    bytes[0] = 0xff;
    std.mem.writeInt(u16, bytes[data_offset + stream_bytes ..][0..2], 0x3800, .little);
    std.mem.writeInt(u16, bytes[data_offset + stream_bytes + 2 ..][0..2], 0x4000, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "table.safetensors", .data = &bytes });
    const records = [_]fitq2.Record{.{
        .name = "engram",
        .kind = .packedrow,
        .layer = 1,
        .role = "table",
        .rank = 2,
        .shape = .{ rows, width, 1, 1, 1, 1, 1, 1 },
        .code2 = .fq6,
        .unit = spec.unit64(),
        .refs = &.{
            .{ .name = "streams", .offset = 0, .nbytes = stream_bytes },
            .{ .name = "scale", .offset = stream_bytes, .nbytes = rows * 2 },
        },
    }};
    var fixture: fitq2.Container = undefined;
    fixture.head.records = &records;
    fixture.head.skipped = &.{};
    fixture.head.shards = &.{.{ .file = "table.safetensors", .bytes = bytes.len, .data_offset = data_offset, .sha256 = @splat(0), .group = "engram" }};

    var er: engram_mod.EngramRuntimeData = undefined;
    er.nvme = engram_mod.EngramNvmeStore.init(allocator);
    defer er.nvme.deinit();
    er.layout.n_layers = 2;
    const n = 1025;
    const span = n * 514;
    const dest = try allocator.alloc(u8, 2 * span);
    defer allocator.free(dest);
    const reference = try allocator.alloc(u8, dest.len);
    defer allocator.free(reference);
    const replica = try allocator.alloc(u8, dest.len);
    defer allocator.free(replica);
    var ids: [2 * n]u64 = undefined;
    var state: Runner.AsyncEngramState = .{
        .er = &er,
        .report_expansion = true,
        .parallel_expansion = true,
        .wide_expansion = true,
        .dual_expansion = true,
        .ea_host = dest.ptr,
        .row_ids_base = &ids,
        .slot_stride = n,
        .m_tokens = n,
        .n_ranks = 2,
    };
    state.rank_ea_hosts[1] = replica.ptr;
    for (0..2) |slot| {
        try er.nvme.registerFitq2Table(slot, &fixture, dir, "engram", rows, width);
        er.layout.layers[slot].n_hash_cols = 1;
        @memset(ids[slot * n ..][0..n], slot);
        const offset = slot * span;
        const split = offset + n * 512;
        state.raw_q_s[slot] = .{ .va = 0, .offset = offset, .size = n * 512 };
        state.raw_sc_s[slot] = .{ .va = 0, .offset = split, .size = n * 2 };
        try er.nvme.project(slot, ids[slot * n ..][0..n], reference[offset..split], reference[split..][0 .. n * 2], null);
    }
    state.rank_raw_q_s[1] = state.raw_q_s;
    state.rank_raw_sc_s[1] = state.raw_sc_s;
    state.run();
    for (0..2) |slot| try state.waitSlot(slot);
    try t.expectEqualSlices(u8, reference, dest);
    try t.expectEqualSlices(u8, reference, replica);
    // Exercise the paired schedule using the same per-table caches,
    // separate destination banks, and independent request row IDs.
    const other = try allocator.alloc(u8, dest.len);
    defer allocator.free(other);
    var ids2 = ids;
    @memset(ids2[0..n], 1);
    @memset(ids2[n..], 0);
    var next: Runner.AsyncEngramState = .{
        .er = &er,
        .ea_host = other.ptr,
        .row_ids_base = &ids2,
        .slot_stride = n,
        .m_tokens = n,
        .raw_q_s = state.raw_q_s,
        .raw_sc_s = state.raw_sc_s,
        .predecessor = &state,
    };
    state.ready = @splat(std.atomic.Value(bool).init(false));
    const peer = try std.Thread.spawn(.{}, Runner.AsyncEngramState.run, .{&next});
    state.run();
    peer.join();
    try next.waitSlot(0);
    try next.waitSlot(1);
    try t.expectEqualSlices(u8, reference, dest);
    try t.expectEqualSlices(u8, reference[span..], other[0..span]);
    try t.expectEqualSlices(u8, reference[0..span], other[span..]);

    state.ready = @splat(std.atomic.Value(bool).init(false));
    ids[0] = rows;
    @memset(replica, 0xff);
    state.run();
    try t.expectError(error.IndexOutOfRange, state.waitSlot(0));
    try state.waitSlot(1);
    try t.expectEqualSlices(u8, reference[span..], replica[span..]);
    next.ready = @splat(std.atomic.Value(bool).init(false));
    next.run();
    try t.expectError(error.IndexOutOfRange, next.waitSlot(0));
    try t.expectError(error.IndexOutOfRange, next.waitSlot(1));
}

test "deepseek41 FITQ2 index scratch keeps i8 history at 262K" {
    var mc = ds41_cfg.defaultModelConfig();
    mc.indexer_n_heads = 32;
    mc.indexer_head_dim = 128;
    mc.kv_source_layer_ids_len = 4;
    mc.compress_ratios_len = 40;
    for ([_]u32{ 2, 8, 14, 20 }, 0..) |id, i| {
        mc.kv_source_layer_ids[i] = @intCast(id);
        mc.compress_ratios[id] = if (id < 20) 2 else 1;
    }
    const spec = arch_spec.specFor(.gfx1030);
    var cfg = RunnerConfig{ .max_seq_len = 262144, .max_chunk = 4096 };
    const full = KvState.estimateBytesForArch(&mc, cfg, spec, .kfd_aql);
    cfg.fitq2_index_scratch = true;
    const compact = KvState.estimateBytesForArch(&mc, cfg, spec, .kfd_aql);
    try std.testing.expectEqual(@as(usize, 624 * 1024 * 1024), 4 * (full - compact));
    try std.testing.expectEqual(@as(usize, 40), indexProjectionRows(cfg, 40));
    try std.testing.expect(!fitq2IndexScratch(&mc, 8, true, true, 0, false));
    try std.testing.expect(!fitq2IndexScratch(&mc, 2, true, true, 0, false));
    try std.testing.expect(!fitq2IndexScratch(&mc, 4, false, true, 0, false));
    try std.testing.expect(!fitq2IndexScratch(&mc, 4, true, false, 0, false));
    try std.testing.expect(!fitq2IndexScratch(&mc, 4, true, true, 128, false));
    try std.testing.expect(!fitq2IndexScratch(&mc, 4, true, true, 0, true));
}

test "deepseek41 FITQ2 index scratch bounds partial rows and last speculative blocks" {
    for ([_]u32{ 1, 2 }) |ratio| {
        const cap = 262144 / ratio + 8;
        for ([_]u32{ 0, 1, 4095, 4096, 131071, 258048, 262143 }) |pos| {
            const start = pos / ratio;
            const rows = (pos + @min(4096, 262144 - pos)) / ratio - start;
            try std.testing.expectEqual(@as(u64, start) * 256, try indexProjectionOffset(0, start, rows, cap, 128));
            try std.testing.expectEqual(@as(u64, 0), try indexProjectionOffset(4104, start, rows, cap, 128));
        }
        try std.testing.expectError(error.InvalidArgs, indexProjectionOffset(4104, 0, 4105, cap, 128));
        try std.testing.expectError(error.InvalidArgs, indexProjectionOffset(4104, cap - 1, 2, cap, 128));
        try std.testing.expectError(error.InvalidArgs, indexProjectionOffset(4104, cap + 1, 1, cap, 128));
    }
}

test "C1 nine preserves six-row split order inside allocated scratch only" {
    const t = std.testing;
    for (7..10) |n| {
        const m: u32 = @intCast(n);
        const normal = if (m == 9) 1 else selectMlaSplitK(72, 16, m, 512, 36);
        try t.expectEqual(@as(u32, 12), Runner.soloMlaSplit(true, 72, 16, m, 512, 36, normal));
        try t.expectEqual(normal, Runner.soloMlaSplit(false, 72, 16, m, 512, 36, normal));
        try t.expectEqual(@as(u32, 8), Runner.soloMlaSplit(true, 72, 16, m, 512, 8, normal));
    }
    try t.expectEqual(@as(u32, 1), Runner.soloMlaSplit(true, 72, 16, 10, 512, 36, 1));
    try t.expectEqual(@as(u32, 1), Runner.soloMlaSplit(true, 72, 8, 9, 512, 36, 1));
    try t.expectEqual(@as(u32, 1), Runner.soloMlaSplit(true, 72, 16, 9, 64, 36, 1));
}

test "C1 nine requires TP4 and wide scratch" {
    for (0..25) |n| try std.testing.expectEqual(n == 9, Runner.allowSoloNine(true, 4, n, 24, true));
    try std.testing.expect(!Runner.allowSoloNine(false, 4, 9, 24, true));
    try std.testing.expect(!Runner.allowSoloNine(true, 2, 9, 24, true));
    try std.testing.expect(!Runner.allowSoloNine(true, 4, 9, 8, true));
    try std.testing.expect(!Runner.allowSoloNine(true, 4, 9, 24, false));
}

test "ds41ShouldBypassIndexer matches score-free topk_radix identity exits" {
    const t = std.testing;
    // Healthy non-cand layer at causal_rows <= idx_topk: bypass enabled.
    try t.expect(KvState.ds41ShouldBypassIndexer(false, false, false, true, false, false, false, 1, 512, 64, 8));
    try t.expect(KvState.ds41ShouldBypassIndexer(false, false, false, true, false, false, false, 512, 512, 64, 8));
    // Boundary: causal_rows > idx_topk must run full scorer.
    try t.expect(!KvState.ds41ShouldBypassIndexer(false, false, false, true, false, false, false, 513, 512, 64, 8));
    try t.expect(!KvState.ds41ShouldBypassIndexer(false, false, false, true, false, false, false, 0, 512, 64, 8));
    // Candidate source allowed iff nblocks <= cand_topk_blocks.
    try t.expect(KvState.ds41ShouldBypassIndexer(false, false, false, true, false, true, false, 512, 512, 64, 8));
    try t.expect(!KvState.ds41ShouldBypassIndexer(false, false, false, true, false, true, false, 512, 512, 64, 7));
    try t.expect(!KvState.ds41ShouldBypassIndexer(false, false, false, true, false, true, false, 512, 512, 0, 8));
    // Guard rails: metal, check_index, parity_graph, no radix kernel, use_cand, prefill_shard.
    try t.expect(!KvState.ds41ShouldBypassIndexer(true, false, false, true, false, false, false, 128, 512, 64, 8));
    try t.expect(!KvState.ds41ShouldBypassIndexer(false, true, false, true, false, false, false, 128, 512, 64, 8));
    try t.expect(!KvState.ds41ShouldBypassIndexer(false, false, true, true, false, false, false, 128, 512, 64, 8));
    try t.expect(!KvState.ds41ShouldBypassIndexer(false, false, false, false, false, false, false, 128, 512, 64, 8));
    try t.expect(!KvState.ds41ShouldBypassIndexer(false, false, false, true, true, false, false, 128, 512, 64, 8));
    try t.expect(!KvState.ds41ShouldBypassIndexer(false, false, false, true, false, false, true, 128, 512, 64, 8));
}

test "deepseek41 candMaskAllocBytes drops 1M-2M dense scratch on compact RDNA paths" {
    const t = std.testing;
    const m2k: usize = 2048;
    const m4k: usize = 4096;
    const c1m: usize = 1_048_576;
    const c2m: usize = 2_097_152;
    const c262k: usize = 262_144;

    // 1M & 2M ctx on compact RDNA: 0 B (saves 2 GiB and 4 GiB per rank).
    try t.expectEqual(@as(usize, 0), candMaskAllocBytes(false, true, 1_048_576, m2k, c1m));
    try t.expectEqual(@as(usize, 0), candMaskAllocBytes(false, true, 2_097_152, m2k, c2m));
    try t.expectEqual(@as(usize, 2 * 1024 * 1024 * 1024), candMaskAllocBytes(false, false, 1_048_576, m2k, c1m));
    try t.expectEqual(@as(usize, 4 * 1024 * 1024 * 1024), candMaskAllocBytes(false, false, 2_097_152, m2k, c2m));

    // Preserve 1024 MiB borrowed tail region strictly for 262K m=4096 non-Metal.
    try t.expect(candMaskNeedsTailBorrow(false, 262_144, m4k, c262k));
    try t.expectEqual(m4k * c262k, candMaskAllocBytes(false, true, 262_144, m4k, c262k));
    try t.expect(!candMaskNeedsTailBorrow(true, 262_144, m4k, c262k));
    try t.expect(!candMaskNeedsTailBorrow(false, 262_144, m2k, c262k));
    try t.expectEqual(@as(usize, 0), candMaskAllocBytes(false, true, 262_144, m2k, c262k));

    // Verify estimateScratchBytesForInit reflects the exact VRAM reclaimed at 1M ctx.
    var mc = model_config.defaultsForArch(.deepseek41);
    mc.hidden_size = 5120;
    mc.num_attention_heads = 64;
    mc.head_dim = 512;
    mc.q_lora_rank = 1536;
    mc.o_lora_rank = 512;
    mc.intermediate_size = 2304;
    mc.shared_expert_intermediate_size = 2304;
    mc.n_routed_experts = 384;
    mc.kv_source_layer_ids_len = 1;
    mc.kv_source_layer_ids[0] = 3;
    mc.compress_ratios[3] = 1;
    mc.candidate_source_layer_id = 20;
    mc.candidate_topk_blocks = 256;
    mc.candidate_block_size = 64;
    const rcfg1m = RunnerConfig{ .max_seq_len = 1_048_576, .max_chunk = 2048 };
    const full = Runner.estimateScratchBytesForInit(&mc, rcfg1m, 4, 0, false, false, false, .fitq2, null);
    const compact = Runner.estimateScratchBytesForInit(&mc, rcfg1m, 4, 0, false, false, false, .fitq2, 0);
    try t.expectEqual(m2k * Runner.maxCompressedLen(&mc, 1_048_576) + 256, full - compact);
    try t.expect(full - compact >= 2 * 1024 * 1024 * 1024);

    // 262K m=4096: allowTailBorrow=false gates off the 1024 MiB tail borrow region,
    // and Forward.scratchBytes uses moe_inter_local instead of full intermediate_size.
    try t.expect(!allowTailBorrow(1, 4, 4096, true, true, true));
    try t.expect(!allowTailBorrow(4, 4, 4096, true, false, true));
    try t.expect(!allowTailBorrow(4, 4, 4096, true, true, false));
    try t.expect(allowTailBorrow(4, 4, 4096, true, true, true));
    var mc262 = mc;
    mc262.candidate_topk_blocks = 2048;
    mc262.candidate_block_size = 8;
    mc262.num_experts_per_tok = 6;
    const rcfg4k: RunnerConfig = .{ .max_seq_len = 262_144, .max_chunk = 4096, .allow_tail_borrow = false };
    const full4k = Runner.estimateScratchBytesForInit(&mc262, rcfg4k, 4, 0, false, false, false, .fitq2, null);
    const compact4k = Runner.estimateScratchBytesForInit(&mc262, rcfg4k, 4, 0, false, false, false, .fitq2, 0);
    try t.expectEqual(m4k * Runner.maxCompressedLen(&mc262, 262_144) + 256, full4k - compact4k);
    try t.expect(full4k - compact4k > 1024 * 1024 * 1024);
    try t.expect(fitq2_experts.Forward.scratchBytes(4096, 6, 5120, 2304) -
        fitq2_experts.Forward.scratchBytes(4096, 6, 5120, 1152) > 64 * 1024 * 1024);
}

test "activeIndexSourceSlots and canAliasEngramAndCand reclaim scratch dynamically" {
    const t = std.testing;
    var mc = model_config.defaultsForArch(.deepseek41);
    mc.hidden_size = 5120;
    mc.num_attention_heads = 64;
    mc.head_dim = 512;
    mc.q_lora_rank = 1536;
    mc.o_lora_rank = 512;
    mc.intermediate_size = 2304;
    mc.shared_expert_intermediate_size = 2304;
    mc.n_routed_experts = 384;
    mc.num_experts_per_tok = 6;
    mc.hc_count = 4;
    mc.indexer_budget = 512;
    mc.kv_source_layer_ids_len = 1;
    mc.kv_source_layer_ids[0] = 3;
    mc.compress_ratios[3] = 1;
    mc.candidate_source_layer_id = 20;
    mc.candidate_topk_blocks = 2048;
    mc.candidate_block_size = 8;
    mc.engram_max_ngram_size = 4;
    mc.engram_n_heads = 8;
    mc.engram_head_dim = 256;

    // activeIndexSourceSlots: 0 -> conservative 16, explicit len -> clamped [1..16].
    mc.index_source_layer_ids_len = 0;
    try t.expectEqual(@as(usize, 16), activeIndexSourceSlots(&mc));
    mc.index_source_layer_ids_len = 8;
    try t.expectEqual(@as(usize, 8), activeIndexSourceSlots(&mc));
    const rcfg4k: RunnerConfig = .{ .max_seq_len = 262_144, .max_chunk = 4096, .allow_tail_borrow = false };
    mc.index_source_layer_ids_len = 0;
    const sel16 = Runner.estimateScratchBytesForInit(&mc, rcfg4k, 4, 0, false, false, false, .fitq2, 0);
    mc.index_source_layer_ids_len = 8;
    const sel8 = Runner.estimateScratchBytesForInit(&mc, rcfg4k, 4, 0, false, false, false, .fitq2, 0);
    try t.expectEqual(@as(usize, 8) * computeSelAllocRows(4096, 4) * mc.indexer_budget * 4, sel16 - sel8);
    try t.expectEqual(@as(usize, 64 * 1024 * 1024), sel16 - sel8);

    // canAliasEngramAndCand: disjoint engram_layer_ids & mask vs overlapping / tail-borrow.
    mc.engram_layer_ids_len = 2;
    mc.engram_layer_ids[0] = 1;
    mc.engram_layer_ids[1] = 14;
    mc.engram_layer_mask = 0;
    try t.expect(canAliasEngramAndCand(&mc, true, false, 16384));
    try t.expect(!canAliasEngramAndCand(&mc, false, false, 16384));
    try t.expect(!canAliasEngramAndCand(&mc, true, true, 16384));
    try t.expect(!canAliasEngramAndCand(&mc, true, false, 0));

    // Engram layer at or after candidate_source_layer_id disables aliasing.
    mc.engram_layer_ids[1] = 20;
    try t.expect(!canAliasEngramAndCand(&mc, true, false, 16384));

    // Mask-only fallback respects highest set bit against candidate_source_layer_id.
    mc.engram_layer_ids_len = 0;
    mc.engram_layer_mask = (@as(u64, 1) << 1) | (@as(u64, 1) << 19);
    try t.expect(canAliasEngramAndCand(&mc, true, false, 16384));
    mc.engram_layer_mask = (@as(u64, 1) << 1) | (@as(u64, 1) << 20);
    try t.expect(!canAliasEngramAndCand(&mc, true, false, 16384));
    mc.engram_layer_mask = 0;
    try t.expect(!canAliasEngramAndCand(&mc, true, false, 16384));

    // Verify estimateScratchBytesForInit reflects the alias savings at 262K m=4096.
    mc.engram_layer_ids_len = 2;
    mc.engram_layer_ids[0] = 1;
    mc.engram_layer_ids[1] = 14;
    const rcfg4k_tb: RunnerConfig = .{ .max_seq_len = 262_144, .max_chunk = 4096, .allow_tail_borrow = true };
    const no_alias = Runner.estimateScratchBytesForInit(&mc, rcfg4k_tb, 4, 0, false, true, false, .fitq2, 0);
    const aliased = Runner.estimateScratchBytesForInit(&mc, rcfg4k, 4, 0, false, true, false, .fitq2, 0);
    const cand_b = std.mem.alignForward(usize, 4096 * 16384 * 4, 256);
    const n_hash_cols: usize = (@max(mc.engram_max_ngram_size, 2) - 1) * @max(mc.engram_n_heads, 1);
    const emb_b = std.mem.alignForward(usize, 4096 * n_hash_cols * @max(mc.engram_head_dim, 256) * 2, 256);
    const kv_b = std.mem.alignForward(usize, 4096 * (mc.hc_count + 1) * mc.hidden_size * 2, 256);
    const kv_sh_b = std.mem.alignForward(usize, 4096 * (((mc.hc_count + 1) * mc.hidden_size) / 4 + 32) * 2, 256);
    try t.expectEqual(@min(cand_b, emb_b + kv_b + kv_sh_b) + 512, no_alias - aliased);
    try t.expect(no_alias - aliased >= 256 * 1024 * 1024);
}

test "scratchLoanRange exposes only span_res_va slots 1..span_cap and reclaims cleanly" {
    const t = std.testing;
    var rk: RankState = undefined;
    rk.span_cap = 8;
    rk.span_res_va = 0x1000_0000;
    rk.span_sub_res_bytes = 160 * 1024 * 1024;
    var ranks = [_]RankState{ rk, rk, rk, rk };
    var rn: Runner = undefined;
    rn.ranks = &ranks;
    rn.fitq2_kv_leases = @splat(.{});
    rn.fitq2_scratch_loan_slot = null;
    const range = rn.scratchLoanRange(0).?;
    // Slot 0 ([0..160 MiB)) stays reserved for single-chunk decode `res_va`.
    try t.expectEqual(@as(u64, 0x1000_0000 + 160 * 1024 * 1024), range.va);
    try t.expectEqual(@as(u64, 7 * 160 * 1024 * 1024), range.bytes);
    // Non-spanned ranks expose nothing.
    ranks[1].span_cap = 0;
    try t.expectEqual(@as(?@TypeOf(range), null), rn.scratchLoanRange(1));
    ranks[2].span_res_va = 0;
    try t.expectEqual(@as(?@TypeOf(range), null), rn.scratchLoanRange(2));
    // reclaimScratchLoan is a no-op when nothing is lent.
    try rn.reclaimScratchLoan();
    try t.expectEqual(@as(?usize, null), rn.fitq2_scratch_loan_slot);

    // kvPages resolves independent per-slot page counts for KV vs prompt-arena slots.
    var kv_plan: fitq2_experts.KvLoan.Plan = .{};
    kv_plan.pages[0] = 3;
    kv_plan.offsets[0] = 0x100;
    var sc_plan: fitq2_experts.KvLoan.Plan = .{};
    sc_plan.pages[0] = 8;
    sc_plan.offsets[0] = 0x200;
    rn.fitq2_kv_plans = @splat(kv_plan);
    rn.fitq2_scratch_plans = @splat(sc_plan);
    rn.fitq2_kv_leases[0].lend(1, 0x2000_0000);
    rn.fitq2_kv_leases[0].lend(0, range.va);
    rn.fitq2_scratch_loan_slot = 0;
    const kp = rn.kvPages(0, 0).?;
    try t.expectEqual(@as(u8, 8), kp.pages[0]);
    try t.expectEqual(range.va + 0x200, kp.va[0]);
    try t.expectEqual(@as(u8, 3), kp.pages[1]);
    try t.expectEqual(@as(u64, 0x2000_0000 + 0x100), kp.va[1]);
    try t.expectEqual(@as(u8, 0), kp.pages[2]);
}

test "computeRankSkewSummary identifies straggling MoE rank and ar2 wait spread" {
    const t = std.testing;
    _ = @import("indexer_stripe.zig");

    var ranks: [4][PROF_BUCKET_COUNT]f64 = @splat(@splat(0.0));
    // Rank 0: fast MoE (1.0ms), waits longest at ar2 (5.2ms).
    ranks[0][1] = 2.0;
    ranks[0][9] = 1.0;
    ranks[0][12] = 5.2;
    // Rank 1: balanced (MoE 2.5ms, ar2 3.7ms).
    ranks[1][1] = 2.0;
    ranks[1][9] = 2.5;
    ranks[1][12] = 3.7;
    // Rank 2: slowest MoE straggler (6.0ms), minimal ar2 wait (0.2ms).
    ranks[2][1] = 2.0;
    ranks[2][9] = 6.0;
    ranks[2][12] = 0.2;
    // Rank 3: medium (MoE 3.0ms, ar2 3.2ms).
    ranks[3][1] = 2.0;
    ranks[3][9] = 3.0;
    ranks[3][12] = 3.2;

    const s = computeRankSkewSummary(&ranks);
    try t.expectEqual(@as(usize, 2), s.slowest_work_rank);
    try t.expectApproxEqAbs(@as(f64, 8.0), s.slowest_work_ms, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 3.0), s.fastest_work_ms, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 5.0), s.work_skew_ms, 1e-9);
    try t.expectEqual(@as(usize, 2), s.slowest_moe_rank);
    try t.expectApproxEqAbs(@as(f64, 6.0), s.slowest_moe_ms, 1e-9);
    try t.expectEqual(@as(usize, 0), s.max_ar2_rank);
    try t.expectApproxEqAbs(@as(f64, 5.2), s.max_ar2_ms, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0.2), s.min_ar2_ms, 1e-9);
    try t.expectApproxEqAbs(@as(f64, 5.0), s.ar2_spread_ms, 1e-9);

    const empty = computeRankSkewSummary(&.{});
    try t.expectEqual(@as(usize, 0), empty.slowest_work_rank);
    try t.expectApproxEqAbs(@as(f64, 0.0), empty.work_skew_ms, 1e-9);
}

test "sortColdMissesHeatAsc streams coldest misses first and preserves resident prefix" {
    const t = std.testing;
    // Slots 0..2 are resident (must remain untouched); slots 2..8 are cold misses.
    var eids = [_]u32{ 99, 88, 5, 2, 7, 1, 4, 3 };
    var heat: [16]u64 = @splat(0);
    heat[5] = 100; // hot prompt-end expert -> must land in final wave
    heat[2] = 10; // cold early expert -> must stream first
    heat[7] = 20; // tied with 4 -> deterministic eid asc (4 before 7)
    heat[4] = 20;
    heat[1] = 1; // coldest -> very first
    heat[3] = 50; // warm -> second-to-last

    Runner.sortColdMissesHeatAsc(eids[2..], &heat);
    try t.expectEqualSlices(u32, &.{ 99, 88, 1, 2, 4, 7, 3, 5 }, &eids);

    // Edge cases: empty & single-element slices.
    var single = [_]u32{42};
    Runner.sortColdMissesHeatAsc(single[0..0], &heat);
    Runner.sortColdMissesHeatAsc(single[0..], &heat);
    try t.expectEqual(@as(u32, 42), single[0]);
}

test "allowSoloVerifyRows keeps m<=8/9 defaults and unlocks m<=16 with wide_m16_cap" {
    const t = std.testing;
    _ = @import("d7_chain.zig");
    try t.expect(!allowSoloVerifyRows(1, true, true, true));
    try t.expect(allowSoloVerifyRows(7, false, false, false));
    try t.expect(!allowSoloVerifyRows(8, false, false, false));
    try t.expect(allowSoloVerifyRows(8, true, false, false));
    try t.expect(!allowSoloVerifyRows(9, true, false, false));
    try t.expect(allowSoloVerifyRows(9, false, true, false));
    try t.expect(!allowSoloVerifyRows(16, true, false, false));
    try t.expect(!allowSoloVerifyRows(16, false, false, true));
    try t.expect(allowSoloVerifyRows(16, true, false, true));
    try t.expect(!allowSoloVerifyRows(17, true, true, true));
}
