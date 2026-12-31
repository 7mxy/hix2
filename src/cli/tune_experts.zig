//! Offline DeepSeek-V4.1 MoE expert-activation profiler (`hix2 tune-experts`).
//!
//! Pure-Zig CLI workflow: runs a balanced multi-domain prompt set (code, math/reasoning,
//! structured JSON, chat, and long-context prefill) or a user-supplied `--corpus`
//! (`.txt` or `.jsonl`) directly through `DeepSeek41Engine` (no HTTP server), records
//! per-`(layer, expert)` `prefill`/`decode`/`draft` activation counts in canonical
//! checkpoint expert-ID space, estimates resident hit rate before vs after tuning,
//! reports 2D-LPT TP load balance, and atomically writes a checkpoint-fingerprinted
//! `hix2-expert-profile/1` JSON sidecar.

const std = @import("std");
const tokenizer_mod = @import("../loader/tokenizer.zig");
const expert_profile_mod = @import("../sched/expert_profile.zig");
const ds41_engine = @import("../model/deepseek41/engine.zig");
const fitq2_experts = @import("../model/deepseek41/fitq2_experts.zig");

pub const TuneOptions = struct {
    tokenizer_path: []const u8,
    corpus_path: ?[]const u8 = null,
    out_path: []const u8,
    max_tokens: u32 = 64,
    resident_per_layer: usize = 0,
    ep_world: u32 = 0,
    baseline_order: ?[]const []const u32 = null,
    baseline_label: []const u8 = "natural",
};

/// Computes global resident experts per layer from per-EP-rank slot capacity.
/// On paired TP=4 (`moe_tp=2, ep_world=2`), ranks in the same pair share experts,
/// so the multiplier is `moe_ep_world` (2), not `tp_world` (4).
pub fn computeGlobalResidentSlots(res_local: u32, moe_ep_world: u32, n_routed_experts: usize) usize {
    if (res_local == 0) return n_routed_experts;
    const ep_w: usize = @max(@as(usize, 1), @as(usize, moe_ep_world));
    return @min(n_routed_experts, @as(usize, res_local) * ep_w);
}

/// Built-in balanced 5-domain prompt set covering code, math/reasoning,
/// structured JSON, chat, and longer-context technical prefill.
pub const DEFAULT_PROMPTS = [_][]const u8{
    // 1. Code (systems / Zig)
    "Write a concise Zig function that performs binary search on a sorted []const u32 slice, returning ?usize, and include a brief note on overflow-safe midpoint calculation and edge cases for empty or duplicate slices.",
    // 2. Code (debugging / Python)
    "Analyze why an async producer-consumer queue using asyncio.Queue can deadlock during graceful shutdown when workers wait on queue.get(), and show the corrected sentinel-based shutdown pattern with proper task_done() handling.",
    // 3. Math & reasoning
    "Find all positive integers n <= 100 such that n^2 + 3n + 5 is divisible by 11. Show every modular arithmetic step clearly and verify the final list of residues.",
    // 4. Structured JSON / tool call
    "Convert the following incident note into strict JSON with keys service, severity, started_utc, affected_regions, root_cause, and action_items (array of {owner, task, eta_hours}). Note: payments-api hit P1 at 2026-04-12T03:15Z in us-east-1 and eu-west-1 after a connection pool exhaustion from a missing query timeout; SRE will cap timeout at 2s within 4h and DB team will add index within 24h.",
    // 5. Chat / technical explanation
    "Compare roof-line bottlenecks of prefill vs decode in sparse Mixture-of-Experts transformers on PCIe-connected GPUs. Explain concisely when host-to-device expert paging becomes bandwidth-bound versus latency-bound, and give two concrete mitigations.",
    // 6. Long-context prefill (multi-section technical specification)
    \\You are reviewing an internal architecture specification for a distributed inference cluster. Read every section carefully and summarize the three highest-risk failure modes along with concrete verification tests for each.
    \\
    \\Section 1 - Topology and Placement: Each node houses eight discrete GPUs connected in two 4-GPU PCIe switch islands bridged through host NUMA roots. Tensor parallelism operates strictly inside an island for decode latency, while cross-island routing uses host pinned staging buffers with explicit release-acquire fences. Expert weights exceeding local VRAM capacity reside in page-locked host memory with deterministic slot ownership computed from canonical checkpoint expert IDs via longest-processing-time (LPT) dealing. Because LPT operates on global layer-by-layer activation counts, the same profile JSON remains valid across TP=2, TP=4, and TP=8 without re-profiling.
    \\
    \\Section 2 - Memory Reclamation and KV Paging: Attention KV cache rows use ring-buffered sliding windows backed by host mirrors when sequence lengths exceed on-device budgets. Checkpoints are captured at fixed token intervals so preempted or cancelled requests can roll back without recomputing earlier prefix chunks. Before any host mirror slot is recycled, the runtime waits for pending asynchronous DMA copy completion events to avoid use-after-free corruption on in-flight attention reads.
    \\
    \\Section 3 - Expert Activation Profiling: During serving, the engine samples routed top-k expert IDs periodically with minimal overhead, mapping post-permutation local IDs back to canonical checkpoint IDs before accumulating into separate prefill, decode, and draft matrices. Updates merge atomically into a checkpoint-fingerprinted sidecar file (<model_dir>/hix2-expert-profile.json when writable, or $XDG_CACHE_HOME/hix2/expert-profiles/<fingerprint>.json on read-only mounts). Strict validation checks architecture, quantization format, layer count, routed expert count, and checkpoint SHA-256 fingerprint before applying a saved profile; mismatched profiles are rejected so stale routing statistics from another checkpoint can never degrade residency or load balance.
    \\
    \\Section 4 - Fault Handling and Verification: Acceptance tests must verify zero NaN/Inf logits across cold 64K-262K prefills, deterministic greedy parity between resident and offloaded execution, zero KFD eviction deltas under sustained load, clean rollback on client disconnect mid-prefill, and strict atomic file replacement under simulated crash interruption during sidecar save.
    \\
    \\Section 5 - Operational Checklist: Confirm fixed GPU power caps remain unmodified, preserve build caches across screening iterations, measure baseline versus tuned estimated resident hit rates across multi-domain corpora, and verify max-to-min rank activation imbalance remains tightly bounded under TP=2/4/8. Provide a concise prioritized risk matrix.
    ,
};

fn extractPromptFromJsonObject(allocator: std.mem.Allocator, val: std.json.Value) !?[]u8 {
    if (val != .object) return null;
    const obj = val.object;
    inline for (.{ "prompt", "text", "content" }) |key| {
        if (obj.get(key)) |fv| {
            if (fv == .string) {
                const tr = std.mem.trim(u8, fv.string, " \t\r\n");
                if (tr.len > 0) return try allocator.dupe(u8, tr);
            }
        }
    }
    if (obj.get("messages")) |mv| {
        if (mv == .array) {
            var buf = std.ArrayList(u8).empty;
            defer buf.deinit(allocator);
            for (mv.array.items) |msg| {
                if (msg != .object) continue;
                const role = if (msg.object.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
                const content = if (msg.object.get("content")) |cv| (if (cv == .string) cv.string else "") else "";
                const tr = std.mem.trim(u8, content, " \t\r\n");
                if (tr.len == 0) continue;
                if (buf.items.len > 0) try buf.append(allocator, '\n');
                if (role.len > 0) {
                    try buf.appendSlice(allocator, role);
                    try buf.appendSlice(allocator, ": ");
                }
                try buf.appendSlice(allocator, tr);
            }
            if (buf.items.len > 0) return try buf.toOwnedSlice(allocator);
        }
    }
    return null;
}

/// Parses a `.txt` or `.jsonl` corpus into owned prompt strings.
/// - When `force_jsonl` is null, auto-detects JSONL when the first non-whitespace byte is `{`.
/// - `.jsonl`: extracts `"prompt"`, `"text"`, `"content"`, or `"messages"` from each line.
/// - `.txt`: splits on blank lines (`\n\n` / `\r\n\r\n`); trims empty blocks.
pub fn parseCorpusPrompts(
    allocator: std.mem.Allocator,
    raw: []const u8,
    force_jsonl: ?bool,
) ![][]u8 {
    const trimmed_all = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed_all.len == 0) return &.{};
    const is_jsonl = force_jsonl orelse (trimmed_all[0] == '{');

    var prompts = std.ArrayList([]u8).empty;
    errdefer {
        for (prompts.items) |p| allocator.free(p);
        prompts.deinit(allocator);
    }

    if (is_jsonl) {
        var line_it = std.mem.splitScalar(u8, trimmed_all, '\n');
        while (line_it.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \t\r");
            if (line.len == 0) continue;
            var parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch continue;
            defer parsed.deinit();
            if (try extractPromptFromJsonObject(allocator, parsed.value)) |p| {
                errdefer allocator.free(p);
                try prompts.append(allocator, p);
            }
        }
    } else {
        var block = std.ArrayList(u8).empty;
        defer block.deinit(allocator);
        var line_it = std.mem.splitScalar(u8, raw, '\n');
        while (line_it.next()) |raw_line| {
            const line = std.mem.trimEnd(u8, raw_line, "\r");
            const only_ws = std.mem.trim(u8, line, " \t").len == 0;
            if (only_ws) {
                const tr = std.mem.trim(u8, block.items, " \t\r\n");
                if (tr.len > 0) {
                    const owned = try allocator.dupe(u8, tr);
                    errdefer allocator.free(owned);
                    try prompts.append(allocator, owned);
                }
                block.clearRetainingCapacity();
            } else {
                if (block.items.len > 0) try block.append(allocator, '\n');
                try block.appendSlice(allocator, line);
            }
        }
        const tr = std.mem.trim(u8, block.items, " \t\r\n");
        if (tr.len > 0) {
            const owned = try allocator.dupe(u8, tr);
            errdefer allocator.free(owned);
            try prompts.append(allocator, owned);
        }
    }
    return try prompts.toOwnedSlice(allocator);
}

fn loadCorpusFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![][]u8 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(32 * 1024 * 1024));
    defer allocator.free(raw);
    const force_jsonl: ?bool = if (std.ascii.endsWithIgnoreCase(path, ".jsonl"))
        true
    else if (std.ascii.endsWithIgnoreCase(path, ".txt"))
        false
    else
        null;
    return parseCorpusPrompts(allocator, raw, force_jsonl);
}

pub fn maxMinRankLoadRatio(
    allocator: std.mem.Allocator,
    counts: []const u64,
    num_layers: usize,
    n_routed_experts: usize,
    tp_world: u32,
) !?f64 {
    if (tp_world <= 1 or num_layers == 0 or n_routed_experts == 0 or (n_routed_experts % tp_world) != 0) return null;
    const rank_loads = try allocator.alloc(u64, tp_world);
    defer allocator.free(rank_loads);
    @memset(rank_loads, 0);
    for (0..num_layers) |li| {
        const layer_counts = counts[li * n_routed_experts ..][0..n_routed_experts];
        const perm = try fitq2_experts.buildLptEpPerm(allocator, layer_counts, tp_world, @intCast(li));
        defer allocator.free(perm);
        for (perm, 0..) |orig_eid, new_gid| {
            rank_loads[new_gid % tp_world] +|= layer_counts[orig_eid];
        }
    }
    var min_load: u64 = std.math.maxInt(u64);
    var max_load: u64 = 0;
    for (rank_loads) |ld| {
        if (ld < min_load) min_load = ld;
        if (ld > max_load) max_load = ld;
    }
    if (max_load == 0 or min_load == 0) return null;
    return @as(f64, @floatFromInt(max_load)) / @as(f64, @floatFromInt(min_load));
}

pub fn runTuneOnEngine(
    allocator: std.mem.Allocator,
    io: std.Io,
    eng: *ds41_engine.DeepSeek41Engine,
    opts: TuneOptions,
    out: anytype,
) !void {
    const ep = if (eng.expert_profile_rec) |*p| p else {
        try out.print("Error: tune-experts requires expert profile sampler attached on DeepSeek41Engine\n", .{});
        return error.ExpertProfileNotAttached;
    };
    if (eng.rn.expert_profile_sampler) |*sampler| {
        sampler.decode_stride = 1;
        sampler.sample_draft_phase = true;
    }

    var tok = try tokenizer_mod.BpeTokenizer.loadFromFile(allocator, opts.tokenizer_path);
    defer tok.deinit();

    var owned_prompts: [][]u8 = &.{};
    defer {
        for (owned_prompts) |p| allocator.free(p);
        if (owned_prompts.len > 0) allocator.free(owned_prompts);
    }
    var prompt_slices: []const []const u8 = &DEFAULT_PROMPTS;
    if (opts.corpus_path) |cp| {
        owned_prompts = try loadCorpusFile(allocator, io, cp);
        if (owned_prompts.len == 0) {
            try out.print("Error: corpus '{s}' produced zero prompts\n", .{cp});
            return error.EmptyCorpus;
        }
        prompt_slices = owned_prompts;
    }

    try out.print(
        "[hix2-tune-experts] model={s} fp={s} tp={d} prompts={d} source={s} max_tokens={d} out={s}\n",
        .{
            ep.model_id,
            ep.checkpoint_fingerprint[0..@min(@as(usize, 12), ep.checkpoint_fingerprint.len)],
            ep.tp_world,
            prompt_slices.len,
            opts.corpus_path orelse "builtin-5domain",
            opts.max_tokens,
            opts.out_path,
        },
    );

    const max_prompt_cap: usize = if (eng.cfg.max_seq_len > opts.max_tokens + 16)
        eng.cfg.max_seq_len - opts.max_tokens - 16
    else
        @max(@as(usize, 1), eng.cfg.max_seq_len / 2);

    var completed: usize = 0;
    var total_prompt_toks: u64 = 0;
    var total_gen_toks: u64 = 0;
    for (prompt_slices, 0..) |prompt, pi| {
        const ids = try tok.encode(allocator, prompt, false);
        defer allocator.free(ids);
        if (ids.len == 0) continue;
        const use_ids = ids[0..@min(ids.len, max_prompt_cap)];
        total_prompt_toks += use_ids.len;
        const rid = try eng.enqueue(use_ids, &.{}, .{
            .max_tokens = opts.max_tokens,
            .temperature = 0.0,
        }, eng.w.mc.eos_token_id);
        var gen_here: u64 = 0;
        while (eng.hasActiveWork()) {
            _ = try eng.step();
            const deltas = try eng.takeDeltas(allocator);
            defer {
                for (deltas) |d| {
                    if (d.audio) |a| allocator.free(a);
                    if (d.top_logprobs) |tl| allocator.free(tl);
                }
                allocator.free(deltas);
            }
            for (deltas) |d| {
                if (d.req_id == rid) gen_here += 1;
            }
        }
        total_gen_toks += gen_here;
        completed += 1;
        try out.print(
            "[hix2-tune-experts] prompt {d}/{d}: prompt_tokens={d} gen_tokens={d}\n",
            .{ pi + 1, prompt_slices.len, use_ids.len, gen_here },
        );
    }

    try ep.recomputeOrder();
    const res_per_layer: usize = if (opts.resident_per_layer > 0 and opts.resident_per_layer <= ep.n_routed_experts)
        opts.resident_per_layer
    else
        ep.n_routed_experts;
    const hr = try expert_profile_mod.estimateBeforeAfterHitRates(allocator, ep, opts.baseline_order, res_per_layer);
    const weighted = try ep.weightedCountsAlloc(allocator, expert_profile_mod.DEFAULT_PHASE_WEIGHTS);
    defer allocator.free(weighted);
    const lpt_ep_world: u32 = if (opts.ep_world > 0) opts.ep_world else ep.tp_world;
    const balance_ratio = try maxMinRankLoadRatio(allocator, weighted, ep.num_layers, ep.n_routed_experts, lpt_ep_world);

    // Save atomically (merging into any matching existing sidecar) and clear sampler counter
    // so `eng.deinit()` does not double-merge the same tuning counts a second time.
    try ep.saveAtomicMerge(io, opts.out_path);
    if (eng.rn.expert_profile_sampler) |*sampler| {
        sampler.samples_since_flush = 0;
    }

    try out.print(
        "[hix2-tune-experts] done: prompts={d} prompt_tokens={d} gen_tokens={d} sampled_tokens(prefill={d},decode={d},draft={d}) activations={d}\n",
        .{
            completed,
            total_prompt_toks,
            total_gen_toks,
            ep.tokens.prefill,
            ep.tokens.decode,
            ep.tokens.draft,
            hr.total_activations,
        },
    );
    try out.print(
        "[hix2-tune-experts] est_resident_hit_rate ({d}/{d} slots/layer, baseline={s}, weights=p{d}/d{d}/r{d}): combined {d:.2}% -> {d:.2}% (delta {s}{d:.2}pp)",
        .{
            res_per_layer,
            ep.n_routed_experts,
            opts.baseline_label,
            expert_profile_mod.DEFAULT_PHASE_WEIGHTS.prefill,
            expert_profile_mod.DEFAULT_PHASE_WEIGHTS.decode,
            expert_profile_mod.DEFAULT_PHASE_WEIGHTS.draft,
            hr.before * 100.0,
            hr.after * 100.0,
            if (hr.after >= hr.before) "+" else "",
            (hr.after - hr.before) * 100.0,
        },
    );
    if (hr.decode_activations > 0) {
        try out.print(
            " | decode {d:.2}% -> {d:.2}% (delta {s}{d:.2}pp)\n",
            .{
                hr.decode_before * 100.0,
                hr.decode_after * 100.0,
                if (hr.decode_after >= hr.decode_before) "+" else "",
                (hr.decode_after - hr.decode_before) * 100.0,
            },
        );
    } else {
        try out.print("\n", .{});
    }
    if (balance_ratio) |br| {
        try out.print("[hix2-tune-experts] 2d_lpt_rank_balance (TP={d}, EP={d}): max/min={d:.4}x\n", .{ ep.tp_world, lpt_ep_world, br });
    }
    try out.print("[hix2-tune-experts] saved: {s}\n", .{opts.out_path});
}

test "parseCorpusPrompts parses txt, jsonl prompt/text/content/messages, and auto-detects" {
    const t = std.testing;
    const a = t.allocator;

    // 1. Plain text blank-line separation
    {
        const raw =
            \\First prompt line 1
            \\First prompt line 2
            \\
            \\   
            \\Second prompt
            \\
        ;
        const ps = try parseCorpusPrompts(a, raw, false);
        defer {
            for (ps) |p| a.free(p);
            a.free(ps);
        }
        try t.expectEqual(@as(usize, 2), ps.len);
        try t.expectEqualStrings("First prompt line 1\nFirst prompt line 2", ps[0]);
        try t.expectEqualStrings("Second prompt", ps[1]);
    }

    // 2. JSONL auto-detect with prompt/text/content/messages and malformed line skip
    {
        const raw =
            \\{"prompt":"Solve 2+2"}
            \\not json
            \\{"text":"Write Zig"}
            \\{"content":"Emit JSON"}
            \\{"messages":[{"role":"system","content":"Be brief"},{"role":"user","content":"Hello"}]}
            \\{"other":"ignored"}
        ;
        const ps = try parseCorpusPrompts(a, raw, null);
        defer {
            for (ps) |p| a.free(p);
            a.free(ps);
        }
        try t.expectEqual(@as(usize, 4), ps.len);
        try t.expectEqualStrings("Solve 2+2", ps[0]);
        try t.expectEqualStrings("Write Zig", ps[1]);
        try t.expectEqualStrings("Emit JSON", ps[2]);
        try t.expectEqualStrings("system: Be brief\nuser: Hello", ps[3]);
    }

    // 3. Built-in default prompt set covers 5+ multi-domain prompts incl. long prefill
    try t.expect(DEFAULT_PROMPTS.len >= 5);
    try t.expect(DEFAULT_PROMPTS[DEFAULT_PROMPTS.len - 1].len >= 1000);
}

test "maxMinRankLoadRatio computes balanced 2D-LPT TP load ratio" {
    const t = std.testing;
    const counts = [_]u64{
        100, 90, 80, 70, 60, 50, 40, 30,
        100, 90, 80, 70, 60, 50, 40, 30,
    };
    const ratio = (try maxMinRankLoadRatio(t.allocator, &counts, 2, 8, 4)).?;
    try t.expect(ratio >= 1.0 and ratio < 1.25);
    const ratio_ep2 = (try maxMinRankLoadRatio(t.allocator, &counts, 2, 8, 2)).?;
    try t.expect(ratio_ep2 >= 1.0 and ratio_ep2 < 1.25);
    try t.expect((try maxMinRankLoadRatio(t.allocator, &counts, 2, 8, 1)) == null);
}

test "computeGlobalResidentSlots uses moe_ep_world for paired TP=4" {
    const t = std.testing;
    // Paired TP=4 (moe_tp=2, ep_world=2): 67 slots/EP-rank -> 134 global, not 268.
    try t.expectEqual(@as(usize, 134), computeGlobalResidentSlots(67, 2, 384));
    // Pure EP=4: 43 slots/EP-rank -> 172 global.
    try t.expectEqual(@as(usize, 172), computeGlobalResidentSlots(43, 4, 384));
    // Replicated / EP=0 fallback: treated as EP=1, clamped to n_routed_experts.
    try t.expectEqual(@as(usize, 64), computeGlobalResidentSlots(64, 0, 384));
    try t.expectEqual(@as(usize, 384), computeGlobalResidentSlots(0, 2, 384));
    try t.expectEqual(@as(usize, 384), computeGlobalResidentSlots(250, 2, 384));
}
