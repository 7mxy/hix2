//! PR B host unit tests for Hy4.1-Flash-INT4 + DFly2.1 (`TP=4`/`EP=4`, disk-Engram,
//! DFly2.1 lossless speculative verification, auto-detection, and EngineBackend vtable).

const std = @import("std");
const model_config = @import("../../loader/model_config.zig");
const hy_cfg = @import("config.zig");
const hy_weights = @import("weights.zig");
const hy_dfly = @import("dfly21.zig");
const hy_runner = @import("runner.zig");
const hy_abi = @import("hix2_hy41_abi.zig");
const hy_loader = @import("loader.zig");
const hy_engine = @import("engine.zig");

fn makeHy41Config() hy_cfg.Hy41Config {
    var cfg = hy_cfg.Hy41Config.initDefault();
    cfg.num_engram_layers = 4;
    const lids = [4]u32{ 2, 12, 22, 32 };
    for (lids, 0..) |lid, i| {
        cfg.engram_layers[i] = .{
            .layer_id_1based = lid,
            .backbone_layer_idx = lid - 1,
            .num_orders = 2,
            .heads_per_order = 8,
            .total_rows = 165_000_000,
        };
    }
    return cfg;
}

test "TpEpShardPlan TP=4 EP=4 geometry and disjoint ownership" {
    const cfg = makeHy41Config();
    var seen_experts: u32 = 0;
    var seen_vocab: u32 = 0;
    var gather_ranks: u32 = 0;

    for (0..4) |r| {
        const plan = try hy_weights.TpEpShardPlan.init(&cfg, 4, @intCast(r), 4, @intCast(r));
        try std.testing.expectEqual(@as(u32, 8), plan.local_sparse_heads);
        try std.testing.expectEqual(@as(u32, 16), plan.local_swa_heads);
        try std.testing.expectEqual(@as(u32, 128), plan.local_expert_count);
        try std.testing.expectEqual(@as(u32, @intCast(r * 128)), plan.local_expert_start);
        try std.testing.expect(plan.ownsExpert(@intCast(r * 128)));
        try std.testing.expect(!plan.ownsExpert(@intCast(((r + 1) % 4) * 128)));
        seen_experts += plan.local_expert_count;
        seen_vocab += plan.local_vocab_count;
        if (plan.isEngramGatherRank()) gather_ranks += 1;
    }
    try std.testing.expectEqual(cfg.n_routed_experts, seen_experts);
    try std.testing.expectEqual(cfg.vocab_size, seen_vocab);
    try std.testing.expectEqual(@as(u32, 1), gather_ranks);
}

test "VramBudget TP=4 EP=4 fits 32 GiB V620 with 262K FP16 KV and 0 GiB Engram" {
    const cfg = makeHy41Config();
    const plan = try hy_weights.TpEpShardPlan.init(&cfg, 4, 0, 4, 0);
    const v620_bytes: u64 = 32 * 1024 * 1024 * 1024;
    const budget = hy_weights.estimateRankVramBudget(&cfg, &plan, v620_bytes, 262_144, 1, 2, 2, true);

    try std.testing.expectEqual(@as(u64, 0), budget.engram_vram_bytes);
    try std.testing.expectEqual(@as(u64, 0), budget.vit_vram_bytes);
    // Routed MoE INT4 EP=4 = ~17.84 GiB/rank.
    try std.testing.expect(budget.routed_moe_bytes > 17 * 1024 * 1024 * 1024);
    try std.testing.expect(budget.routed_moe_bytes < 18 * 1024 * 1024 * 1024);
    // Total resident weights < 23 GiB/rank, KV @ 262K FP16 < 4 GiB, fits with > 5 GiB spare!
    try std.testing.expect(budget.total_resident_bytes < 23 * 1024 * 1024 * 1024);
    try std.testing.expect(budget.kv_cache_bytes < 4 * 1024 * 1024 * 1024);
    try std.testing.expect(budget.fitsInDevice(v620_bytes));
    try std.testing.expect(budget.headroom_bytes > 5 * 1024 * 1024 * 1024);

    // c=4 x 262K INT8 KV also fits on 32 GiB V620!
    const b_c4 = hy_weights.estimateRankVramBudget(&cfg, &plan, v620_bytes, 262_144, 4, 1, 1, true);
    try std.testing.expect(b_c4.fitsInDevice(v620_bytes));

    // Excluded tensors check (ViT + Engram tables never loaded to VRAM).
    try std.testing.expect(hy_weights.isExcludedFromVram("vit.layers.0.self_attn.q_proj.weight"));
    try std.testing.expect(hy_weights.isExcludedFromVram("model.layers.1.engram_layer.multi_head_embedding.embedding.weight"));
    try std.testing.expect(!hy_weights.isExcludedFromVram("model.layers.1.engram_layer.value_proj.weight"));
}

test "Engram rank-0 P2P broadcast frame roundtrip (12 KiB/tok across 4 layers)" {
    const allocator = std.testing.allocator;
    const per_layer_bytes: usize = 1 * 16 * 192; // 3,072 B/layer/tok
    var l0: [per_layer_bytes]u8 = undefined;
    var l1: [per_layer_bytes]u8 = undefined;
    var l2: [per_layer_bytes]u8 = undefined;
    var l3: [per_layer_bytes]u8 = undefined;
    @memset(&l0, 0x11);
    @memset(&l1, 0x22);
    @memset(&l2, 0x33);
    @memset(&l3, 0x44);

    const frame = try hy_engine.packEngramBroadcastFrame(
        allocator,
        1,
        4,
        16,
        192,
        &.{ &l0, &l1, &l2, &l3 },
    );
    defer allocator.free(frame);

    try std.testing.expectEqual(@sizeOf(hy_engine.EngramBroadcastHeader) + hy_engine.ENGRAM_BYTES_PER_TOK_TOTAL, frame.len);
    const s2 = try hy_engine.unpackEngramLayerSlice(frame, 2);
    try std.testing.expectEqual(@as(u32, 1), s2.hdr.num_tokens);
    try std.testing.expectEqualSlices(u8, &l2, s2.rows);
}

test "DFly2.1 KV-Share key list, lossless greedy verify, bonus token, and --speculator none" {
    const cfg = makeHy41Config();
    var dfly = hy_dfly.Dfly21State.init(cfg.dfly, true);
    try std.testing.expectEqual(@as(u64, 0), dfly.extra_kv_bytes);
    try std.testing.expectEqual(@as(u32, 25), try dfly.targetKvLayer(0));
    try std.testing.expectEqual(@as(u32, 41), try dfly.targetKvLayer(4));

    const ctx = [_]i32{ 10, 20, 30 };
    var key_list: [2176]i32 = undefined;
    const cap = try dfly.buildKeyList(&ctx, 100, 2, &key_list);
    try std.testing.expectEqual(@as(usize, 2176), cap);
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 100, 101, 102, -1 }, key_list[0..7]);

    // Partial match: 3 accepted + 1 mismatch bonus = 4 emitted tokens.
    const draft = [_]u32{ 11, 22, 33, 44, 55, 66, 77 };
    const tgt_partial = [_]u32{ 11, 22, 33, 99, 55, 66, 77, 88 };
    const out_p = try dfly.verifyGreedy(50, &draft, &tgt_partial);
    try std.testing.expectEqual(@as(u32, 3), out_p.accepted_count);
    try std.testing.expectEqual(@as(u32, 4), out_p.emit_count);
    try std.testing.expectEqual(@as(u32, 99), out_p.next_anchor);
    try std.testing.expectEqual(@as(u32, 54), out_p.next_pos);
    try std.testing.expectEqualSlices(u32, &.{ 11, 22, 33, 99 }, out_p.emit_tokens[0..4]);

    // Full match: all 7 draft + bonus = 8 emitted tokens.
    const tgt_full = [_]u32{ 11, 22, 33, 44, 55, 66, 77, 123 };
    const out_f = try dfly.verifyGreedy(54, &draft, &tgt_full);
    try std.testing.expectEqual(@as(u32, 7), out_f.accepted_count);
    try std.testing.expectEqual(@as(u32, 8), out_f.emit_count);
    try std.testing.expectEqual(@as(u32, 123), out_f.next_anchor);
    try std.testing.expectEqual(@as(u32, 62), out_f.next_pos);

    try std.testing.expectApproxEqAbs(@as(f64, 10.0 / 14.0), dfly.telemetry.acceptRate(), 1e-6);

    // Reference fuse012 + logit_correction slot scale sanity.
    var blocks = [_]f32{ 1, 1, 1, 1, 1, 1, 1, 1 }; // 4 slots x 2 hidden
    const fused = [_]f32{ 2.0, 4.0 };
    hy_dfly.fuse012Ref(&blocks, 4, 2, &fused, &.{ 0.5, 0.5 }, &.{ -0.5, 0.25 }, &.{ 1.0, 0.0 });
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), blocks[0], 1e-6); // slot 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), blocks[2], 1e-6); // slot 1
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), blocks[4], 1e-6); // slot 2
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), blocks[6], 1e-6); // slot 3 untouched

    var logits = [_]f32{ 0.5, -0.5 };
    hy_dfly.applyLogitCorrectionSlotRef(&logits, &.{ 2.0, -1.0 }, &.{ 1.0, 2.0, 3.0, 0.0 }, 0.5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), logits[0], 1e-6); // 0.5 + (2-2)*0.5
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), logits[1], 1e-6); // -0.5 + 6*0.5
}

test "Hy41KernelSet count and layer dispatch plan" {
    try std.testing.expectEqual(@as(usize, 58), hy_runner.Hy41KernelSet.kernelCount());
    const cfg = makeHy41Config();
    var steps: [20]hy_runner.LayerStep = undefined;

    // Layer 0: sparse + dense + no Engram.
    const n0 = hy_runner.buildLayerPlan(&cfg, 0, &steps);
    try std.testing.expectEqual(hy_runner.LayerStep.ihc_attn_pre, steps[0]);
    try std.testing.expect(std.mem.indexOfScalar(hy_runner.LayerStep, steps[0..n0], .compressed_indexer) != null);
    try std.testing.expect(std.mem.indexOfScalar(hy_runner.LayerStep, steps[0..n0], .dense_ffn) != null);
    try std.testing.expect(std.mem.indexOfScalar(hy_runner.LayerStep, steps[0..n0], .engram_inject) == null);

    // Layer 1: sparse + LatentMoE + Engram.
    const n1 = hy_runner.buildLayerPlan(&cfg, 1, &steps);
    try std.testing.expectEqual(hy_runner.LayerStep.engram_inject, steps[0]);
    try std.testing.expect(std.mem.indexOfScalar(hy_runner.LayerStep, steps[0..n1], .latent_moe_ep) != null);
    try std.testing.expect(std.mem.indexOfScalar(hy_runner.LayerStep, steps[0..n1], .compressed_indexer) != null);

    // Layer 2: SWA + LatentMoE + no Engram.
    const n2 = hy_runner.buildLayerPlan(&cfg, 2, &steps);
    try std.testing.expect(std.mem.indexOfScalar(hy_runner.LayerStep, steps[0..n2], .compressed_indexer) == null);
    try std.testing.expect(std.mem.indexOfScalar(hy_runner.LayerStep, steps[0..n2], .engram_inject) == null);
}

test "Hy41Engine backend vtable, --speculator none, telemetry JSON, and model_config auto-detect" {
    const allocator = std.testing.allocator;
    const cfg = makeHy41Config();

    const eng = try hy_engine.Hy41Engine.init(allocator, .{ .speculator_mode = .none }, cfg, 0, 0);
    defer eng.deinit();

    const Hook = struct {
        fn next(_: *hy_engine.Hy41Engine, req: *hy_engine.PendingReq) anyerror!u32 {
            return if (req.generated == 1) 120_025 else 42;
        }
    };
    eng.step_hook = Hook.next;

    const be = eng.asBackend();
    try std.testing.expectEqual(model_config.ModelArch.hy41, be.modelInfo().arch);
    try std.testing.expect(!be.modelInfo().is_real_weights);
    const id = try be.enqueue(&.{ 1, 2, 3 }, &.{}, .{ .max_tokens = 8 }, null);
    try std.testing.expect(be.hasActiveWork());
    try std.testing.expect(try be.step());
    try std.testing.expect(try be.step());
    const deltas = try be.takeDeltas(allocator);
    defer allocator.free(deltas);
    try std.testing.expectEqual(@as(usize, 2), deltas.len);
    try std.testing.expectEqual(id, deltas[0].req_id);
    try std.testing.expectEqual(@as(u32, 42), deltas[0].token_id);
    try std.testing.expect(deltas[1].finished);
    try std.testing.expectEqual(@as(u64, 2), eng.snapshotTelemetry().dfly.disabled_steps);

    const prof = (try be.formatProfileJson(allocator)).?;
    defer allocator.free(prof);
    try std.testing.expect(std.mem.indexOf(u8, prof, "\"dfly_accept_rate\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, prof, "\"engram_hit_rate\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, prof, "\"kfd_evicted_ms_delta\"") != null);

    // Auto-detection from exact `hy_v4_flash` config.json.
    const cfg_json =
        \\{"architectures":["HYV4FlashForConditionalGeneration"],"model_type":"hy_v4_flash","text_config":{"hidden_size":3072,"num_hidden_layers":42,"vocab_size":120832,"num_attention_heads":32,"qk_rope_head_dim":64,"n_routed_experts":512}}
    ;
    const mc = try model_config.parseConfigJson(allocator, cfg_json);
    try std.testing.expectEqual(model_config.ModelArch.hy41, mc.arch);

    // Explicit out_stride for batched TP=4 vocab slices (matches a3c97855 ABI).
    const lm_args = hy_dfly.makeDflyLmHeadArgs(1, 2, 3, 4, 7, 30_208, 3072, 30_208, 120_832, true, false);
    try std.testing.expectEqual(@as(u32, 120_832), lm_args.out_stride);
    try std.testing.expectEqual(@as(u32, 30_208), lm_args.out_row_offset);
    const lc_args = hy_dfly.makeDflyLcLogitArgs(1, 2, 3, 4, 5, 7, 30_208, 128, 3, 60_416, 120_832);
    try std.testing.expectEqual(@as(u32, 120_832), lc_args.out_stride);
    try std.testing.expectEqual(@as(u32, 60_416), lc_args.out_row_offset);
    try std.testing.expectEqual(@as(u32, 3), lc_args.slot_id);
}

test "PR B review fixes: runner semantic analysis, dense out_stride, broadcast LE/overflow/trailing, weights guards, dfly bounds, kvBytesPerSeq" {
    const allocator = std.testing.allocator;

    // P1 #2: force full semantic analysis of Hy41KernelSet.load & Hy41Runtime.init/forwardGreedy.
    _ = &hy_runner.Hy41KernelSet.load;
    _ = &hy_runner.Hy41Runtime.forwardGreedy;
    _ = &hy_runner.Hy41Runtime.forwardGreedyAll;
    _ = &hy_runner.Hy41Runtime.draftDfly21;
    _ = &hy_runner.Hy41Runtime.commitSpecTail;
    _ = &hy_weights.Hy41Weights.loadFromManifest;
    _ = &hy_loader.Hy41Manifest.open;

    // P1 #1: Hix2Hy41DenseArgs out_stride explicit + zero fallback (72 B).
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(hy_abi.Hix2Hy41DenseArgs));
    const dn_default = hy_abi.Hix2Hy41DenseArgs{ .m_tokens = 3, .n_out = 64, .k_in = 128, .out_row_offset = 0, .out_stride = 0 };
    const dn_eff_def: u32 = if (dn_default.out_stride != 0) dn_default.out_stride else dn_default.n_out;
    try std.testing.expectEqual(@as(u32, 64), dn_eff_def);
    const dn_tp = hy_abi.Hix2Hy41DenseArgs{ .m_tokens = 2, .n_out = 30_208, .k_in = 3072, .out_row_offset = 60_416, .out_stride = 120_832 };
    const dn_eff_tp: u32 = if (dn_tp.out_stride != 0) dn_tp.out_stride else dn_tp.n_out;
    try std.testing.expectEqual(@as(u64, 120_832 + 60_421), @as(u64, 1) * dn_eff_tp + (dn_tp.out_row_offset + 5));

    // P1 #3 + P2 #6: EngramBroadcastHeader LE roundtrip, overflow rejection, trailing-byte rejection.
    const big_hdr = hy_engine.EngramBroadcastHeader{
        .num_tokens = std.math.maxInt(u32),
        .num_layers = 4,
        .cols_per_layer = std.math.maxInt(u32),
        .row_bytes = 192,
    };
    try std.testing.expectError(error.Overflow, big_hdr.payloadBytes());
    try std.testing.expectError(
        error.Overflow,
        hy_engine.packEngramBroadcastFrame(allocator, std.math.maxInt(u32), 4, std.math.maxInt(u32), 192, &.{ &.{}, &.{}, &.{}, &.{} }),
    );
    var hdr_buf: [hy_engine.EngramBroadcastHeader.WIRE_BYTES]u8 = undefined;
    const good_hdr = hy_engine.EngramBroadcastHeader{ .num_tokens = 1, .num_layers = 1, .cols_per_layer = 2, .row_bytes = 4 };
    try good_hdr.writeTo(&hdr_buf);
    try std.testing.expectEqual(@as(u32, hy_engine.EngramBroadcastHeader.MAGIC), std.mem.readInt(u32, hdr_buf[0..4], .little));
    const parsed_hdr = try hy_engine.EngramBroadcastHeader.readFrom(&hdr_buf);
    try std.testing.expectEqual(good_hdr.num_tokens, parsed_hdr.num_tokens);
    try std.testing.expectEqual(good_hdr.row_bytes, parsed_hdr.row_bytes);

    const frame = try hy_engine.packEngramBroadcastFrame(allocator, 1, 1, 2, 4, &.{"ABCDEFGH"});
    defer allocator.free(frame);
    const trailing = try allocator.alloc(u8, frame.len + 1);
    defer allocator.free(trailing);
    @memcpy(trailing[0..frame.len], frame);
    trailing[frame.len] = 0;
    try std.testing.expectError(error.BroadcastFrameTrailingBytes, hy_engine.unpackEngramLayerSlice(trailing, 0));

    // P2 #7: vtStep must not mutate prefill_tokens/decode_tokens/generated when step_hook errors.
    const cfg = makeHy41Config();
    const eng_err = try hy_engine.Hy41Engine.init(allocator, .{ .speculator_mode = .none }, cfg, 0, 0);
    defer eng_err.deinit();
    const FailHook = struct {
        fn run(_: *hy_engine.Hy41Engine, _: *hy_engine.PendingReq) anyerror!u32 {
            return error.SimulatedGpuFailure;
        }
    };
    eng_err.step_hook = FailHook.run;
    const be_err = eng_err.asBackend();
    _ = try be_err.enqueue(&.{ 1, 2, 3, 4 }, &.{}, .{ .max_tokens = 4 }, null);
    try std.testing.expectError(error.SimulatedGpuFailure, be_err.step());
    try std.testing.expectEqual(@as(u64, 0), eng_err.telemetry.prefill_tokens);
    try std.testing.expectEqual(@as(u64, 0), eng_err.telemetry.decode_tokens);
    try std.testing.expectEqual(@as(usize, 0), eng_err.queue.items[0].generated);
    try std.testing.expectEqual(@as(u64, 0), eng_err.dfly.telemetry.disabled_steps);

    // P2 #8: estimateRankVramBudget guards (first_k_dense_replace > layers, engram_max_ngram_size == 0)
    // and attachDiskEngramTables re-attach does not leak or double-count.
    var weird_cfg = cfg;
    weird_cfg.first_k_dense_replace = weird_cfg.num_hidden_layers + 5;
    weird_cfg.engram_max_ngram_size = 0;
    const plan = try hy_weights.TpEpShardPlan.init(&cfg, 4, 0, 4, 0);
    const wb = hy_weights.estimateRankVramBudget(&weird_cfg, &plan, 32 * 1024 * 1024 * 1024, 65_536, 1, 2, 2, true);
    try std.testing.expectEqual(@as(u64, 0), wb.routed_moe_bytes);

    // P2 #9: vocab alignment check rejects unaligned TP>1 shard when dfly.has_own_lm_head=true.
    var unaligned_cfg = cfg;
    unaligned_cfg.vocab_size = 120_836; // /4 = 30209, not 128-aligned
    try std.testing.expectError(error.VocabShardNotFp8BlockAligned, hy_weights.TpEpShardPlan.init(&unaligned_cfg, 4, 0, 4, 0));

    // P2 #9: INT8 KV budget accounts for 2B/row FP16 scales and matches Hy41Engine.kvBytesPerSeq().
    const eng_i8 = try hy_engine.Hy41Engine.init(allocator, .{ .max_seq_len = 262_144, .kv_i8 = true }, cfg, 0, 0);
    defer eng_i8.deinit();
    const b_i8 = hy_weights.estimateRankVramBudget(&cfg, &plan, 32 * 1024 * 1024 * 1024, 262_144, 1, 1, 1, true);
    try std.testing.expectEqual(b_i8.kv_cache_bytes, eng_i8.kvBytesPerSeq());

    // P2 #8: re-attaching disk Engram tables replaces slot cleanly without double-counting.
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const raw: [4 * 16]u8 = @splat(0x5A);
    try tmp.dir.writeFile(io, .{ .sub_path = "e.bin", .data = &raw });
    const abs_path = try tmp.dir.realPathFileAlloc(io, "e.bin", allocator);
    defer allocator.free(abs_path);
    var manifest = hy_loader.Hy41Manifest{
        .allocator = allocator,
        .config = cfg,
        .dir = undefined,
    };
    const shard_path = try allocator.dupe(u8, abs_path);
    defer allocator.free(shard_path);
    manifest.num_engram_shards = 1;
    manifest.engram_shards[0] = .{
        .slot = 0,
        .layer_id_1based = 2,
        .backbone_layer_idx = 1,
        .shard_path = shard_path,
        .data_offset = 0,
        .total_rows = 4,
        .head_dim = 8,
        .row_bytes = 16,
        .dtype = .bf16,
    };
    var weights = try hy_weights.Hy41Weights.initSkeleton(allocator, cfg, plan);
    defer weights.deinit();
    try weights.attachDiskEngramTables(&manifest, 4);
    try std.testing.expectEqual(@as(u32, 1), weights.num_engram_tables);
    try weights.attachDiskEngramTables(&manifest, 4);
    try std.testing.expectEqual(@as(u32, 1), weights.num_engram_tables);

    // P3 #11: DFly2.1 buildKeyList slot bounds & verifyGreedy specTokensPerStep bound.
    var dfly = hy_dfly.Dfly21State.init(cfg.dfly, true);
    dfly.cfg.logit_correction_num_slots = 4;
    var kl: [2176]i32 = undefined;
    try std.testing.expectError(error.InvalidDraftSlot, dfly.buildKeyList(&.{}, 10, 8, &kl));
    try std.testing.expectError(error.PositionOverflow, dfly.buildKeyList(&.{}, std.math.maxInt(u32), 1, &kl));
    try std.testing.expectError(error.TooManyDraftTokens, dfly.verifyGreedy(0, &.{ 1, 2, 3, 4, 5 }, &.{ 1, 2, 3, 4, 5, 6 }));
}

test "Hy41 PR C: engine caps generation at max_seq_len before SequenceTooLong" {
    const alloc = std.testing.allocator;
    const cfg = hy_cfg.Hy41Config.initDefault();
    var eng = try hy_engine.Hy41Engine.init(alloc, .{
        .max_seq_len = 8,
        .max_chunk = 8,
        .tp_world = 4,
        .ep_world = 4,
        .speculator_mode = .none,
    }, cfg, 0, 0);
    defer eng.deinit();

    const Mock = struct {
        fn step(_: *hy_engine.Hy41Engine, _: *hy_engine.PendingReq) anyerror!u32 {
            return 42; // never EOS
        }
    };
    eng.step_hook = Mock.step;

    try std.testing.expectEqual(@as(usize, 3), eng.effectiveMaxTokens(6, 100));
    try std.testing.expectEqual(@as(usize, 1), eng.effectiveMaxTokens(8, 100));
    try std.testing.expectError(error.PromptExceedsMaxSeqLen, eng.asBackend().enqueue(&.{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, &.{}, .{ .max_tokens = 4 }, null));

    const req_id = try eng.asBackend().enqueue(&.{ 1, 2, 3, 4, 5, 6 }, &.{}, .{ .max_tokens = 100 }, null);
    var total: usize = 0;
    var last_finished = false;
    var last_reason: []const u8 = "";
    while (try eng.asBackend().step()) {
        const deltas = try eng.asBackend().takeDeltas(alloc);
        defer alloc.free(deltas);
        for (deltas) |d| {
            try std.testing.expectEqual(req_id, d.req_id);
            total += 1;
            last_finished = d.finished;
            last_reason = d.finish_reason;
        }
    }
    try std.testing.expectEqual(@as(usize, 3), total);
    try std.testing.expect(last_finished);
    try std.testing.expectEqualStrings("length", last_reason);
}

test "Hy41 PR C: single-slot engine reports accurate active=1 waiting=N metrics and auto KV mode" {
    const alloc = std.testing.allocator;
    const cfg = hy_cfg.Hy41Config.initDefault();
    var eng = try hy_engine.Hy41Engine.init(alloc, .{
        .max_seq_len = 16,
        .max_chunk = 8,
        .max_active_seqs = 1,
        .tp_world = 4,
        .ep_world = 4,
        .speculator_mode = .none,
    }, cfg, 0, 0);
    defer eng.deinit();
    _ = try eng.asBackend().enqueue(&.{ 1, 2 }, &.{}, .{ .max_tokens = 4 }, null);
    _ = try eng.asBackend().enqueue(&.{ 3, 4 }, &.{}, .{ .max_tokens = 4 }, null);
    const snap = eng.asBackend().snapshotMetrics();
    try std.testing.expectEqual(@as(usize, 1), snap.active_requests);
    try std.testing.expectEqual(@as(usize, 1), snap.waiting_requests);
    try std.testing.expectEqual(@as(usize, 1), snap.max_active_seqs);
}

test "Hy41 PR C: DFly2.1 partial acceptance selects accepted row and confidence gating shortens/stops drafting" {
    const cfg = hy_cfg.Hy41Config.initDefault();
    var dfly = hy_dfly.Dfly21State.init(cfg.dfly, true);

    // Partial acceptance: verify ran m=8 rows (last_target_row=7), accepted 2 drafts -> row 2 (not 7).
    const outcome = try dfly.verifyGreedy(
        10,
        &.{ 101, 102, 103, 104, 105, 106, 107 },
        &.{ 101, 102, 999, 104, 105, 106, 107, 108 },
    );
    try std.testing.expectEqual(@as(u32, 2), outcome.accepted_count);
    try std.testing.expectEqual(@as(u32, 3), outcome.emit_count);
    try std.testing.expectEqual(@as(u32, 2), hy_runner.Hy41Runtime.selectDflyTargetRow(outcome.accepted_count, 7));
    // commitSpecTail updates last_target_row = min(emit_count - 1, last_target_row).
    try std.testing.expectEqual(@as(u32, 2), hy_runner.Hy41Runtime.selectDflyTargetRow(outcome.emit_count - 1, 7));
    // Bounds clamp when accepted_slot exceeds last populated row (e.g., plain decode m=1 -> 0).
    try std.testing.expectEqual(@as(u32, 0), hy_runner.Hy41Runtime.selectDflyTargetRow(3, 0));
    // Full acceptance keeps final proposed row.
    try std.testing.expectEqual(@as(u32, 7), hy_runner.Hy41Runtime.selectDflyTargetRow(7, 7));

    // Confidence gating activation requires config enabled, weights loaded (va != 0), and dfly state present.
    try std.testing.expect(hy_runner.Hy41Runtime.isDflyConfidenceGatingActive(true, 0x1000, &dfly));
    try std.testing.expect(!hy_runner.Hy41Runtime.isDflyConfidenceGatingActive(false, 0x1000, &dfly));
    try std.testing.expect(!hy_runner.Hy41Runtime.isDflyConfidenceGatingActive(true, 0, &dfly));
    try std.testing.expect(!hy_runner.Hy41Runtime.isDflyConfidenceGatingActive(true, 0x1000, null));

    // Default threshold = 0.25 => logit = ln(0.25 / 0.75) = -ln(3) ~= -1.0986.
    try std.testing.expect(!hy_runner.Hy41Runtime.shouldStopDraftOnConfidence(&dfly, 0.0)); // sigmoid=0.5 >= 0.25
    try std.testing.expect(!hy_runner.Hy41Runtime.shouldStopDraftOnConfidence(&dfly, -1.0)); // sigmoid~=0.2689 >= 0.25
    try std.testing.expect(hy_runner.Hy41Runtime.shouldStopDraftOnConfidence(&dfly, -1.2)); // sigmoid~=0.2315 < 0.25
    try std.testing.expect(hy_runner.Hy41Runtime.shouldStopDraftOnConfidence(&dfly, std.math.nan(f32))); // fail-closed
    // Clean fallback when dfly_state is null (confidence gating disabled/absent).
    try std.testing.expect(!hy_runner.Hy41Runtime.shouldStopDraftOnConfidence(null, -10.0));
}

test "Hy41 MLA split-K online softmax merge + sink parity (FP16 and INT8 KV)" {
    const D: usize = 64;
    const K_LEN: usize = 130;
    const N_SPLITS: usize = 8;
    const LOG2E: f32 = 1.44269504088896340736;
    var prng = std.Random.DefaultPrng.init(0x41_5017);
    const rng = prng.random();

    var q: [D]f32 = undefined;
    var kv_f16: [K_LEN][D]f32 = undefined;
    var kv_i8: [K_LEN][D]i8 = undefined;
    var kv_sc: [K_LEN]f32 = undefined;
    for (0..D) |d| q[d] = (rng.float(f32) - 0.5) * 0.5;
    for (0..K_LEN) |ki| {
        const sc = 0.01 + rng.float(f32) * 0.03;
        kv_sc[ki] = sc;
        for (0..D) |d| {
            const v = (rng.float(f32) - 0.5) * 2.0;
            kv_f16[ki][d] = @floatCast(@as(f16, @floatCast(v)));
            const qv = std.math.clamp(@round(v / sc), -127.0, 127.0);
            kv_i8[ki][d] = @intFromFloat(qv);
        }
    }

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const sinks = [_]?f32{ null, -5.0, 1.5, 8.0 };

    inline for (.{ false, true }) |is_i8| {
        for (sinks) |sink_opt| {
            // Single-pass reference.
            var ref_m: f32 = sink_opt orelse -3.402823466e+38;
            var logits: [K_LEN]f32 = undefined;
            for (0..K_LEN) |ki| {
                var dot: f32 = 0.0;
                if (is_i8) {
                    for (0..D) |d| dot += q[d] * @as(f32, @floatFromInt(kv_i8[ki][d]));
                    dot *= kv_sc[ki];
                } else {
                    for (0..D) |d| dot += q[d] * kv_f16[ki][d];
                }
                logits[ki] = dot * scale;
                ref_m = @max(ref_m, logits[ki]);
            }
            var ref_l: f32 = if (sink_opt) |sv| @exp2((sv - ref_m) * LOG2E) else 0.0;
            var ref_out: [D]f32 = @splat(0.0);
            for (0..K_LEN) |ki| {
                const w = @exp2((logits[ki] - ref_m) * LOG2E);
                ref_l += w;
                if (is_i8) {
                    const ws = w * kv_sc[ki];
                    for (0..D) |d| ref_out[d] += ws * @as(f32, @floatFromInt(kv_i8[ki][d]));
                } else {
                    for (0..D) |d| ref_out[d] += w * kv_f16[ki][d];
                }
            }
            for (0..D) |d| ref_out[d] /= ref_l;

            // Multi-CTA split-K (N_SPLITS x 8 waves) + reduce with learnable sink.
            var sp_m: [N_SPLITS]f32 = undefined;
            var sp_l: [N_SPLITS]f32 = undefined;
            var sp_acc: [N_SPLITS][D]f32 = undefined;
            for (0..N_SPLITS) |sp| {
                var wm: [8]f32 = @splat(-3.402823466e+38);
                var wl: [8]f32 = @splat(0.0);
                var wacc: [8][D]f32 = @splat(@splat(0.0));
                for (0..8) |wave| {
                    var ki = sp * 8 + wave;
                    while (ki < K_LEN) : (ki += N_SPLITS * 8) {
                        var dot: f32 = 0.0;
                        if (is_i8) {
                            for (0..D) |d| dot += q[d] * @as(f32, @floatFromInt(kv_i8[ki][d]));
                            dot *= kv_sc[ki];
                        } else {
                            for (0..D) |d| dot += q[d] * kv_f16[ki][d];
                        }
                        const logit = dot * scale;
                        const m_new = @max(wm[wave], logit);
                        const alpha = @exp2((wm[wave] - m_new) * LOG2E);
                        const wc = @exp2((logit - m_new) * LOG2E);
                        wm[wave] = m_new;
                        wl[wave] = wl[wave] * alpha + wc;
                        if (is_i8) {
                            const wsc = wc * kv_sc[ki];
                            for (0..D) |d| wacc[wave][d] = wacc[wave][d] * alpha + wsc * @as(f32, @floatFromInt(kv_i8[ki][d]));
                        } else {
                            for (0..D) |d| wacc[wave][d] = wacc[wave][d] * alpha + wc * kv_f16[ki][d];
                        }
                    }
                }
                var sm: f32 = -3.402823466e+38;
                for (0..8) |w| if (wl[w] > 0.0) {
                    sm = @max(sm, wm[w]);
                };
                var sl: f32 = 0.0;
                var sacc: [D]f32 = @splat(0.0);
                for (0..8) |w| if (wl[w] > 0.0) {
                    const ws = @exp2((wm[w] - sm) * LOG2E);
                    sl += wl[w] * ws;
                    for (0..D) |d| sacc[d] += wacc[w][d] * ws;
                };
                sp_m[sp] = sm;
                sp_l[sp] = sl;
                sp_acc[sp] = sacc;
            }

            var gm: f32 = sink_opt orelse -3.402823466e+38;
            for (0..N_SPLITS) |sp| if (sp_l[sp] > 0.0) {
                gm = @max(gm, sp_m[sp]);
            };
            var gl: f32 = if (sink_opt) |sv| @exp2((sv - gm) * LOG2E) else 0.0;
            var wscale: [N_SPLITS]f32 = @splat(0.0);
            for (0..N_SPLITS) |sp| if (sp_l[sp] > 0.0) {
                wscale[sp] = @exp2((sp_m[sp] - gm) * LOG2E);
                gl += sp_l[sp] * wscale[sp];
            };
            const inv_l: f32 = if (gl > 0.0) 1.0 / gl else 0.0;
            for (0..D) |d| {
                var sum: f32 = 0.0;
                for (0..N_SPLITS) |sp| if (wscale[sp] != 0.0) {
                    sum += sp_acc[sp][d] * wscale[sp];
                };
                try std.testing.expectApproxEqAbs(ref_out[d], sum * inv_l, 1e-5);
            }
        }
    }
}

test "Hy41 indexer score_16h Wave32 packed-key parity vs scalar reference" {
    const H: usize = 16;
    const D: usize = 128;
    const G: usize = 6;
    const scale: f32 = (1.0 / @sqrt(@as(f32, @floatFromInt(H)))) * (1.0 / @sqrt(@as(f32, @floatFromInt(D))));
    var prng = std.Random.DefaultPrng.init(0x16_1280);
    const rng = prng.random();

    var q_idx: [H][D]f16 = undefined;
    var hw: [H]f16 = undefined;
    var k_grp: [G][D]f16 = undefined;
    for (0..H) |h| {
        hw[h] = @floatCast(rng.float(f32) - 0.3);
        for (0..D) |d| q_idx[h][d] = @floatCast((rng.float(f32) - 0.5) * 0.5);
    }
    for (0..G) |g| {
        for (0..D) |d| k_grp[g][d] = @floatCast((rng.float(f32) - 0.5) * 0.5);
    }

    for (0..G) |g| {
        // Scalar reference.
        var ref_total: f32 = 0.0;
        for (0..H) |h| {
            var dot: f32 = 0.0;
            for (0..D) |d| dot += @as(f32, @floatCast(q_idx[h][d])) * @as(f32, @floatCast(k_grp[g][d]));
            const r = if (dot > 0.0) dot else 0.0;
            ref_total += (@as(f32, @floatCast(hw[h])) * scale) * r;
        }
        // Wave32 lane-partitioned dot2 (4 f16/lane) with pre-scaled hw.
        var got_total: f32 = 0.0;
        for (0..H) |h| {
            var lane_dots: [32]f32 = @splat(0.0);
            for (0..32) |lane| {
                const base = lane * 4;
                var d0: f32 = 0.0;
                d0 = @mulAdd(f32, @floatCast(q_idx[h][base + 0]), @floatCast(k_grp[g][base + 0]), d0);
                d0 = @mulAdd(f32, @floatCast(q_idx[h][base + 1]), @floatCast(k_grp[g][base + 1]), d0);
                d0 = @mulAdd(f32, @floatCast(q_idx[h][base + 2]), @floatCast(k_grp[g][base + 2]), d0);
                d0 = @mulAdd(f32, @floatCast(q_idx[h][base + 3]), @floatCast(k_grp[g][base + 3]), d0);
                lane_dots[lane] = d0;
            }
            var dot: f32 = 0.0;
            for (lane_dots) |ld| dot += ld;
            const r = if (dot > 0.0) dot else 0.0;
            got_total = @mulAdd(f32, @as(f32, @floatCast(hw[h])) * scale, r, got_total);
        }
        try std.testing.expectApproxEqAbs(ref_total, got_total, 1e-5);
    }
}
