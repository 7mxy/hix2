const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const hal = @import("../hal/hal.zig");
const ArenaMod = @import("arena.zig");
const KvPagerMod = @import("kv_pager.zig");
const RadixMod = @import("radix_tree.zig");
const kv_offload = @import("kv_offload.zig");
const prefill = @import("../model/inkling2/prefill.zig");
const batched_decode = @import("../model/inkling2/batched_decode.zig");
const cb = @import("../model/inkling2/engine.zig");
const decode = @import("../model/inkling2/decode.zig");

const BlitCopyArgs = extern struct {
    dst_va: u64,
    src_va: u64,
    nbytes: u64,
};

fn fillKvPattern(bytes: []u8, layer_idx: usize, blk_idx: usize, tag: u32) void {
    const words: [*]u32 = @ptrCast(@alignCast(bytes.ptr));
    for (0..bytes.len / 4) |i| {
        const seed = @as(u32, @intCast(layer_idx * 131 + blk_idx * 17)) +% tag;
        const x = (@as(u32, @intCast(i)) *% 0x9E37_79B9) ^ (seed *% 0x85EB_CA6B);
        words[i] = x ^ (x >> 13);
    }
}

fn checkKvPattern(bytes: []const u8, layer_idx: usize, blk_idx: usize, tag: u32) bool {
    const words: [*]const u32 = @ptrCast(@alignCast(bytes.ptr));
    for (0..bytes.len / 4) |i| {
        const seed = @as(u32, @intCast(layer_idx * 131 + blk_idx * 17)) +% tag;
        const x = (@as(u32, @intCast(i)) *% 0x9E37_79B9) ^ (seed *% 0x85EB_CA6B);
        if (words[i] != (x ^ (x >> 13))) return false;
    }
    return true;
}

fn runPromptAndCollect(
    allocator: std.mem.Allocator,
    eng: *cb.ContinuousBatchEngine,
    prompt: []const u32,
    max_tokens: u32,
) ![]u32 {
    var out_toks = std.ArrayList(u32).empty;
    errdefer out_toks.deinit(allocator);
    const rid = try eng.enqueue(prompt, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    while (try eng.step()) {
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id == rid) try out_toks.append(allocator, d.token_id);
        }
    }
    return out_toks.toOwnedSlice(allocator);
}

fn runTwoStaggeredAndCollect(
    allocator: std.mem.Allocator,
    eng: *cb.ContinuousBatchEngine,
    prompt0: []const u32,
    prompt1: []const u32,
    max_tokens: u32,
    pre_steps: usize,
) !struct { tok0: []u32, tok1: []u32 } {
    var out0 = std.ArrayList(u32).empty;
    errdefer out0.deinit(allocator);
    var out1 = std.ArrayList(u32).empty;
    errdefer out1.deinit(allocator);

    const r0 = try eng.enqueue(prompt0, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    for (0..pre_steps) |_| {
        _ = try eng.step();
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id == r0) try out0.append(allocator, d.token_id);
        }
    }
    const r1 = try eng.enqueue(prompt1, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    while (try eng.step()) {
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id == r0) try out0.append(allocator, d.token_id);
            if (d.req_id == r1) try out1.append(allocator, d.token_id);
        }
    }
    return .{
        .tok0 = try out0.toOwnedSlice(allocator),
        .tok1 = try out1.toOwnedSlice(allocator),
    };
}

pub fn runTestKvOffload(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q_compute: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    p3_k: prefill.Phase3Kernels,
    bk: batched_decode.BatchedDecodeKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const q_copy = try device.createQueue(0, .normal);
    defer device.destroyQueue(q_copy);

    const blit_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "blit_copy.hsaco");
    const blit_k = try device.getKernel(blit_mod, "hix2_blit_copy");

    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_kv_offload_test");
    defer {
        const dir_z = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dir_z) |dz| {
            @memcpy(dz, tmp_dir);
            _ = linux.rmdir(dz.ptr);
            allocator.free(dz);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrint(allocator, "{s}/kv_spill.bin", .{tmp_dir});
    defer allocator.free(disk_path);

    // -----------------------------------------------------------------------
    // 1. Live GPU 3-tier RadixTree KV offload roundtrip (Qwen4 10-layer geo)
    // -----------------------------------------------------------------------
    {
        const specs: [10]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
        const tracked = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        const n_phys: usize = 8;
        const req_bytes = KvPagerMod.KvPager.requiredArenaBytes(.int8_per32, &specs, 2, n_phys, 256, 2, 256);
        var arena = try ArenaMod.VramArena.init(device, 0, req_bytes + 4096, mem_kind);
        defer arena.deinit(device);

        var pager = try KvPagerMod.KvPager.init(allocator, device, &arena, .int8_per32, &specs, 2, n_phys, 256, 2, 256);
        defer pager.deinit();

        const blk_bytes = pager.block_bytes; // 18432 B
        var store = try kv_offload.KvOffloadStore.init(allocator, device, q_copy, .{
            .dev_idx = 0,
            .block_bytes = blk_bytes,
            .num_tracked_layers = tracked.len,
            .num_ram_slots = 4,
            .disk_path = disk_path,
        });
        defer store.deinit();

        var tree = RadixMod.RadixTree.initWithLayers(allocator, &tracked);
        defer tree.deinit();
        defer _ = tree.clearAllWithOffload(&pager, &store);

        const host_blk = try allocator.alloc(u8, blk_bytes);
        defer allocator.free(host_blk);
        const host_chk = try allocator.alloc(u8, blk_bytes);
        defer allocator.free(host_chk);
        const scratch_vram = try device.allocMem(0, blk_bytes, mem_kind);
        defer device.freeMem(scratch_vram);

        var prompt: [96]u32 = undefined; // 6 blocks
        for (&prompt, 0..) |*t, i| t.* = @intCast(1000 + i);
        try pager.ensureRangeAllLayers(0, 0, 96);

        for (0..6) |lb| {
            for (tracked) |l| {
                const pb = pager.host_tables[l][lb];
                fillKvPattern(host_blk, l, lb, 0xCAFE_0001);
                try device.copyH2D(arena.buf, pager.kv_pool_slices[l].offset + @as(usize, pb) * blk_bytes, host_blk);
            }
        }

        _ = try tree.insertFromSeq(&pager, 0, &prompt, 7);
        pager.freeSequence(0);

        const dem = try tree.demoteLruToOffload(&pager, &store, 6);
        if (dem != 6 or tree.offloaded_ram_blocks != 4 or tree.offloaded_disk_blocks != 2 or store.stats.spills_to_disk != 2) {
            return error.VerificationFailed;
        }
        for (tracked) |l| {
            if (pager.freeBlocksRemaining(l) != n_phys) return error.VerificationFailed;
        }

        // Poison every VRAM block across all 10 layers
        @memset(host_blk, 0xA5);
        for (tracked) |l| {
            for (0..n_phys) |pb| {
                try device.copyH2D(arena.buf, pager.kv_pool_slices[l].offset + pb * blk_bytes, host_blk);
            }
        }

        // Async promote Disk/RAM -> VRAM overlapping via cross-queue hardware barrier on q_compute
        const mr = try tree.bindPrefixWithOffload(&pager, &store, q_compute, 1, &prompt, null);
        if (mr.matched_blocks != 6 or mr.snapshot_slot != 7 or tree.offloaded_ram_blocks != 0 or tree.offloaded_disk_blocks != 0) {
            return error.VerificationFailed;
        }

        const max_l = pager.maxLogicalBlocksForLayer(0);
        for (0..6) |lb| {
            for (tracked) |l| {
                const pb = pager.host_tables[l][1 * max_l + lb];
                const args = BlitCopyArgs{
                    .dst_va = scratch_vram.va,
                    .src_va = pager.kv_pool_slices[l].va + @as(u64, pb) * blk_bytes,
                    .nbytes = blk_bytes,
                };
                try device.submitKernel(q_compute, blit_k, .{ 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig);
                try device.waitSignal(q_compute, sig, 5_000_000_000);
                try device.copyD2H(host_chk, scratch_vram, 0);
                if (!checkKvPattern(host_chk, l, lb, 0xCAFE_0001)) return error.VerificationFailed;
            }
        }

        try store.drainAll();
        if (store.freeRamSlots() != 4) return error.VerificationFailed;

        pager.freeSequence(1);
        _ = tree.clearAllWithOffload(&pager, &store);
        for (tracked) |l| {
            if (pager.freeBlocksRemaining(l) != n_phys) return error.VerificationFailed;
        }
        try out.print("[PASS] kv_offload_radix_3tier (layers=10 blks=6 d2h={d} disk_w={d} disk_r={d} h2d={d}): exact=true\n", .{
            store.stats.demotions_d2h,
            store.stats.spills_to_disk,
            store.stats.loads_from_disk,
            store.stats.promotions_h2d,
        });
    }

    // -----------------------------------------------------------------------
    // 2. Active sequence swap-out / swap-in on GPU
    // -----------------------------------------------------------------------
    {
        const specs: [10]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
        const tracked = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        const n_phys: usize = 6;
        const req_bytes = KvPagerMod.KvPager.requiredArenaBytes(.int8_per32, &specs, 2, n_phys, 256, 2, 256);
        var arena = try ArenaMod.VramArena.init(device, 0, req_bytes + 4096, mem_kind);
        defer arena.deinit(device);

        var pager = try KvPagerMod.KvPager.init(allocator, device, &arena, .int8_per32, &specs, 2, n_phys, 256, 2, 256);
        defer pager.deinit();

        const blk_bytes = pager.block_bytes;
        var store = try kv_offload.KvOffloadStore.init(allocator, device, q_copy, .{
            .dev_idx = 0,
            .block_bytes = blk_bytes,
            .num_tracked_layers = tracked.len,
            .num_ram_slots = 4,
        });
        defer store.deinit();

        const host_blk = try allocator.alloc(u8, blk_bytes);
        defer allocator.free(host_blk);
        const host_chk = try allocator.alloc(u8, blk_bytes);
        defer allocator.free(host_chk);
        const scratch_vram = try device.allocMem(0, blk_bytes, mem_kind);
        defer device.freeMem(scratch_vram);

        try pager.ensureRangeAllLayers(0, 0, 64); // 4 blocks
        for (0..4) |lb| {
            for (tracked) |l| {
                const pb = pager.host_tables[l][lb];
                fillKvPattern(host_blk, l, lb, 0xBEEF_0042);
                try device.copyH2D(arena.buf, pager.kv_pool_slices[l].offset + @as(usize, pb) * blk_bytes, host_blk);
            }
        }

        var swapped = try store.offloadSeqToRam(allocator, &pager, &tracked, 0, 4);
        if (pager.freeBlocksRemaining(0) != n_phys or store.freeRamSlots() != 0) return error.VerificationFailed;

        @memset(host_blk, 0x5A);
        for (tracked) |l| {
            for (0..n_phys) |pb| {
                try device.copyH2D(arena.buf, pager.kv_pool_slices[l].offset + pb * blk_bytes, host_blk);
            }
        }

        try store.restoreSeqFromRam(allocator, &pager, &tracked, q_compute, 0, &swapped);
        const max_l = pager.maxLogicalBlocksForLayer(0);
        for (0..4) |lb| {
            for (tracked) |l| {
                const pb = pager.host_tables[l][lb % max_l];
                const args = BlitCopyArgs{
                    .dst_va = scratch_vram.va,
                    .src_va = pager.kv_pool_slices[l].va + @as(u64, pb) * blk_bytes,
                    .nbytes = blk_bytes,
                };
                try device.submitKernel(q_compute, blit_k, .{ 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig);
                try device.waitSignal(q_compute, sig, 5_000_000_000);
                try device.copyD2H(host_chk, scratch_vram, 0);
                if (!checkKvPattern(host_chk, l, lb, 0xBEEF_0042)) return error.VerificationFailed;
            }
        }
        try store.drainAll();
        if (store.freeRamSlots() != 4) return error.VerificationFailed;
        pager.freeSequence(0);
        if (pager.freeBlocksRemaining(9) != n_phys) return error.VerificationFailed;
        try out.print("[PASS] kv_offload_seq_preempt (layers=10 blks=4 swap_out={d} swap_in={d}): exact=true\n", .{
            store.stats.seq_swaps_out,
            store.stats.seq_swaps_in,
        });
    }

    // -----------------------------------------------------------------------
    // 3. End-to-End ContinuousBatchEngine prefix demote -> pressure -> promote parity
    // -----------------------------------------------------------------------
    {
        var eng = try cb.ContinuousBatchEngine.initWithConfig(allocator, device, q_compute, mem_kind, .{
            .kv_mode = .int8_per32,
            .speculator_mode = .none,
            .prefill_chunk = 32,
            .blocks_per_visit = 18,
            .max_seq_len = 512,
            .max_active_seqs = 2,
            .kv_offload_ram_mb = 16,
        }, p3_k, bk, null);
        defer eng.deinit();

        var prompt_a: [128]u32 = undefined;
        var prompt_b: [128]u32 = undefined;
        var prompt_c: [128]u32 = undefined;
        for (0..128) |i| {
            prompt_a[i] = @intCast((i * 17 + 13) % (decode.VOCAB_SIZE - 32) + 8);
            prompt_b[i] = @intCast((i * 29 + 101) % (decode.VOCAB_SIZE - 32) + 8);
            prompt_c[i] = @intCast((i * 43 + 317) % (decode.VOCAB_SIZE - 32) + 8);
        }

        const toks_a_cold = try runPromptAndCollect(allocator, &eng, &prompt_a, 4);
        defer allocator.free(toks_a_cold);

        // Disjoint prompts B & C force VRAM pressure on blocks_per_visit=18 -> demote Prompt A to Host RAM
        const toks_b = try runPromptAndCollect(allocator, &eng, &prompt_b, 4);
        defer allocator.free(toks_b);
        const toks_c = try runPromptAndCollect(allocator, &eng, &prompt_c, 4);
        defer allocator.free(toks_c);

        if (eng.total_kv_offload_demotions == 0) return error.VerificationFailed;

        // Re-run Prompt A -> must restore demoted KV blocks from RAM -> VRAM and hit exact tokens
        const hits_before = eng.total_radix_hits;
        const prom_before = eng.total_kv_offload_promotions;
        const toks_a_hot = try runPromptAndCollect(allocator, &eng, &prompt_a, 4);
        defer allocator.free(toks_a_hot);

        if (eng.total_kv_offload_promotions <= prom_before) return error.VerificationFailed;
        if (eng.total_radix_hits <= hits_before) return error.VerificationFailed;
        if (!std.mem.eql(u32, toks_a_cold, toks_a_hot)) {
            try out.print("FAIL kv_offload_engine_e2e parity: cold={any} hot={any}\n", .{ toks_a_cold, toks_a_hot });
            return error.VerificationFailed;
        }

        try out.print("[PASS] kv_offload_engine_e2e (demotions={d} promotions={d} radix_hits={d} evictions={d}): exact=true\n", .{
            eng.total_kv_offload_demotions,
            eng.total_kv_offload_promotions,
            eng.total_radix_hits,
            eng.total_radix_evictions,
        });
    }

    // -----------------------------------------------------------------------
    // 4. Live Preemption Swap-Out / Swap-In E2E Parity (VRAM Pressure on .decoding slot)
    // -----------------------------------------------------------------------
    {
        var p0: [112]u32 = undefined;
        var p1: [112]u32 = undefined;
        for (0..112) |i| {
            p0[i] = @intCast((i * 19 + 23) % (decode.VOCAB_SIZE - 32) + 8);
            p1[i] = @intCast((i * 37 + 151) % (decode.VOCAB_SIZE - 32) + 8);
        }

        const base = blk: {
            var eng_base = try cb.ContinuousBatchEngine.initWithConfig(allocator, device, q_compute, mem_kind, .{
                .kv_mode = .int8_per32,
                .speculator_mode = .none,
                .prefill_chunk = 32,
                .blocks_per_visit = 64,
                .max_seq_len = 512,
                .max_active_seqs = 2,
            }, p3_k, bk, null);
            defer eng_base.deinit();

            const res = try runTwoStaggeredAndCollect(allocator, &eng_base, &p0, &p1, 20, 5);
            if (eng_base.total_preemptions != 0) {
                allocator.free(res.tok0);
                allocator.free(res.tok1);
                return error.VerificationFailed;
            }
            break :blk res;
        };
        defer allocator.free(base.tok0);
        defer allocator.free(base.tok1);

        var eng_swap = try cb.ContinuousBatchEngine.initWithConfig(allocator, device, q_compute, mem_kind, .{
            .kv_mode = .int8_per32,
            .speculator_mode = .none,
            .prefill_chunk = 32,
            .blocks_per_visit = 16,
            .max_seq_len = 512,
            .max_active_seqs = 2,
            .kv_offload_ram_mb = 16,
        }, p3_k, bk, null);
        defer eng_swap.deinit();

        const swapped = try runTwoStaggeredAndCollect(allocator, &eng_swap, &p0, &p1, 20, 5);
        defer allocator.free(swapped.tok0);
        defer allocator.free(swapped.tok1);

        if (eng_swap.total_preemptions == 0 or eng_swap.total_seq_swaps_out == 0 or eng_swap.total_seq_swaps_in == 0) {
            try out.print(
                "[FAIL] kv_offload_live_preempt_swap: preempts={d} swap_out={d} swap_in={d}\n",
                .{ eng_swap.total_preemptions, eng_swap.total_seq_swaps_out, eng_swap.total_seq_swaps_in },
            );
            return error.VerificationFailed;
        }
        if (!std.mem.eql(u32, base.tok0, swapped.tok0) or !std.mem.eql(u32, base.tok1, swapped.tok1)) {
            try out.print("[FAIL] kv_offload_live_preempt_swap: token mismatch vs unpreempted baseline\n", .{});
            return error.VerificationFailed;
        }
        eng_swap.clearRadixCache();
        if (eng_swap.m.pager.freeBlocksRemaining(5) != 16) {
            try out.print("[FAIL] kv_offload_live_preempt_swap: VRAM block leak ({d}/16)\n", .{eng_swap.m.pager.freeBlocksRemaining(5)});
            return error.VerificationFailed;
        }

        try out.print(
            "[PASS] kv_offload_live_preempt_swap (preempts={d} swaps_out={d} swaps_in={d} ram_free={d}/{d}): exact=true\n",
            .{
                eng_swap.total_preemptions,
                eng_swap.total_seq_swaps_out,
                eng_swap.total_seq_swaps_in,
                eng_swap.kv_offload.?.store.freeRamSlots(),
                eng_swap.kv_offload.?.store.num_ram_slots,
            },
        );
    }
}

test "ShadowKV policy plans 200K-262K+ low-rank K + SDMA0 V offload and validates constraints" {
    const policy = kv_offload.ShadowKvPolicy{};

    // Below 200K without a tight VRAM budget: disabled, dense KV stays resident.
    const d_128k = try kv_offload.planShadowKvOffload(policy, 128_000);
    try std.testing.expect(!d_128k.enabled);
    try std.testing.expectEqual(@as(u64, 0), d_128k.host_v_offload_bytes);
    try std.testing.expectEqual(@as(u64, 0), d_128k.vram_bytes_saved);
    try std.testing.expectEqual(d_128k.dense_kv_bytes, d_128k.residentVramBytes());
    try std.testing.expectEqual(@as(u32, 100), d_128k.compression_ratio_x100);
    try std.testing.expectError(error.ShadowKvDisabled, d_128k.buildSdmaVCopySeg(0x1000, 0x2000, 1));

    // At 200K and 262K+ target tiers: ShadowKV activates on SDMA0 (.bulk) with ~4x VRAM reduction.
    const tiers = [_]u32{ 200_000, 262_144, 524_288 };
    for (tiers) |ctx_toks| {
        const desc = try kv_offload.planShadowKvOffload(policy, ctx_toks);
        try std.testing.expect(desc.enabled);
        try std.testing.expectEqual(hal.SdmaLane.bulk, desc.sdma_lane);
        try std.testing.expect(desc.vram_k_shadow_bytes < desc.dense_kv_bytes);
        try std.testing.expect(desc.host_v_offload_bytes > 0);
        try std.testing.expectEqual(desc.vram_k_shadow_bytes, desc.residentVramBytes());
        try std.testing.expectEqual(desc.dense_kv_bytes - desc.vram_k_shadow_bytes, desc.vram_bytes_saved);
        try std.testing.expectEqual(@as(u64, 0), desc.per_layer_k_bytes % policy.align_bytes);
        try std.testing.expectEqual(@as(u64, 0), desc.per_layer_v_block_bytes % policy.align_bytes);
        // head_dim=128 (K+V = 256) -> shadow low-rank K=64 yields 4.00x (400) ratio.
        try std.testing.expectEqual(@as(u32, 400), desc.compression_ratio_x100);

        const seg = try desc.buildSdmaVCopySeg(0x100000, 0x200000, 4);
        try std.testing.expectEqual(@as(u64, 4) * desc.per_layer_v_block_bytes, seg.nbytes);
    }

    // Tight VRAM budget triggers ShadowKV below 200K and reports fits_vram_budget accurately.
    // At 65,536 tokens: dense K+V = 8 GiB, low-rank K (rank 64) = 2 GiB -> enabled & fits 3 GiB budget.
    const budget_policy = kv_offload.ShadowKvPolicy{
        .vram_kv_budget_bytes = 3 * 1024 * 1024 * 1024,
    };
    const d_budget = try kv_offload.planShadowKvOffload(budget_policy, 65_536);
    try std.testing.expect(d_budget.enabled);
    try std.testing.expect(d_budget.fits_vram_budget);

    // At 262,144 tokens: low-rank K (rank 64) = 8 GiB -> enabled & exceeds 4 GiB budget.
    const d_over = try kv_offload.planShadowKvOffload(.{
        .vram_kv_budget_bytes = 4 * 1024 * 1024 * 1024,
    }, 262_144);
    try std.testing.expect(d_over.enabled);
    try std.testing.expect(!d_over.fits_vram_budget);

    // Alignment and bounds checks on SDMA0 copy segment builder.
    const d_262k = try kv_offload.planShadowKvOffload(policy, 262_144);
    try std.testing.expectError(error.InvalidAlignment, d_262k.buildSdmaVCopySeg(0x100080, 0x200000, 1));
    try std.testing.expectError(error.NullBufferVa, d_262k.buildSdmaVCopySeg(0, 0x200000, 1));
    try std.testing.expectError(error.InvalidArgs, d_262k.buildSdmaVCopySeg(0x100000, 0x200000, 0));
    try std.testing.expectError(error.InvalidArgs, d_262k.buildSdmaVCopySeg(0x100000, 0x200000, d_262k.num_blocks + 1));

    // Reject invalid policies (non-SDMA0 lane, invalid rank, bad alignment, bad context bounds).
    try std.testing.expectError(error.InvalidSdmaLane, kv_offload.planShadowKvOffload(.{ .sdma_lane = .prefetch }, 262_144));
    try std.testing.expectError(error.InvalidArgs, kv_offload.planShadowKvOffload(.{ .key_low_rank = 0 }, 262_144));
    try std.testing.expectError(error.InvalidArgs, kv_offload.planShadowKvOffload(.{ .key_low_rank = 256, .full_head_dim = 128 }, 262_144));
    try std.testing.expectError(error.InvalidAlignment, kv_offload.planShadowKvOffload(.{ .align_bytes = 3000 }, 262_144));
    try std.testing.expectError(error.InvalidArgs, kv_offload.planShadowKvOffload(.{ .min_context_tokens = 262_144, .target_context_tokens = 128_000 }, 262_144));
    // arXiv:2604.08426 guardrail: disabling lossless recall is rejected.
    try std.testing.expectError(error.LosslessRecallRequired, kv_offload.planShadowKvOffload(.{ .lossless_recall_enabled = false }, 262_144));
    try std.testing.expectError(error.InvalidArgs, kv_offload.planShadowKvOffload(.{ .puzzle_kv_rank = 256, .full_head_dim = 128 }, 262_144));

    // Wave F4 extended policy fields: lossless recall override, PuzzleKV, SALS, TidalDecode, KVTC.
    const f4_desc = try kv_offload.planShadowKvOffload(.{
        .require_lossless_recall = true,
        .puzzle_kv_rank = 8,
        .sals_enabled = true,
        .tidal_refresh_interval = 8,
        .kvtc_cold_transform = .hadamard_int8,
    }, 262_144);
    try std.testing.expect(f4_desc.enabled);
    try std.testing.expect(f4_desc.lossless_recall_available);
    try std.testing.expect(f4_desc.lossless_recall_required);
    try std.testing.expect(!f4_desc.canUseLossyShadow());
    try std.testing.expectEqual(@as(u16, 8), f4_desc.puzzle_kv_rank);
    try std.testing.expectEqual(@as(u64, (16 + 128) * 8 * 2), f4_desc.puzzle_per_page_basis_bytes);
    try std.testing.expect(f4_desc.sals_summary_bytes > 0);
    try std.testing.expectEqual(@as(u32, 8), f4_desc.tidal_refresh_interval);
    try std.testing.expectEqual(kv_offload.KvtcBlockHeader.TransformKind.hadamard_int8, f4_desc.kvtc_cold_transform);
}

test "Wave F4 PuzzleKV per-page basis and arXiv:2604.08426 lossless recall guardrail" {
    const low_err = try kv_offload.PuzzleKvPageBasis.initFromResidual(7, 3, 2, 128, 8, 2, 2000, 12, 8192);
    try low_err.validate();
    try std.testing.expect(low_err.calibration_free);
    try std.testing.expectEqual(@as(u16, KvPagerMod.BLOCK_SIZE), low_err.block_tokens);
    try std.testing.expectEqual(@as(u64, 4096), low_err.rawPageBytes());
    try std.testing.expectEqual(@as(u64, 2304), low_err.expectedBasisBytes());
    try std.testing.expect(low_err.compressionRatioX100() > 170);
    try std.testing.expect(!low_err.needsLosslessRecall(8192));

    // High residual energy (e.g. rare needle / dense Text2JSON page) forces lossless recall.
    const high_err = try kv_offload.PuzzleKvPageBasis.initFromResidual(8, 3, 2, 128, 8, 2, 12_000, 90, 8192);
    try high_err.validate();
    try std.testing.expect(high_err.force_lossless_recall);
    try std.testing.expect(high_err.needsLosslessRecall(8192));

    // Oversized rank where basis >= raw page forces lossless recall instead of expanding memory.
    const bloated = try kv_offload.PuzzleKvPageBasis.initFromResidual(9, 0, 0, 128, 64, 2, 0, 0, 8192);
    try std.testing.expect(bloated.force_lossless_recall);
    try std.testing.expectError(error.InvalidArgs, kv_offload.PuzzleKvPageBasis.initFromResidual(0, 0, 0, 128, 0, 2, 0, 0, 8192));
    try std.testing.expectError(error.InvalidArgs, kv_offload.PuzzleKvPageBasis.initFromResidual(0, 0, 0, 128, 256, 2, 0, 0, 8192));
}

test "Wave F4 SALS RoPE-free latent summary and Quest per-page min/max upper bounds" {
    const dim = kv_offload.SALS_SKETCH_DIM;
    const keys = [_][dim]f32{
        .{ -1.0, 2.0, 0.5, -3.0, 1.0, 0.0, -0.5, 4.0 },
        .{ 3.0, -1.0, 1.5, 2.0, -2.0, 0.5, 1.5, -2.0 },
        .{ 0.5, 0.5, -1.0, 0.0, 0.5, -1.0, 0.25, 1.0 },
    };
    var summary = try kv_offload.SalsLatentSummary.initFromSamples(42, 64, &keys);
    try summary.validate();
    try std.testing.expect(summary.rope_stripped);
    try std.testing.expectEqual(@as(u16, 3), summary.token_count);

    // Every sample key lies inside [quest_min, quest_max] and dot(q, k) <= questUpperBoundDot(q).
    const q = [dim]f32{ 2.0, -1.5, 0.75, -0.5, 3.0, -2.0, 1.25, -1.0 };
    const ub = try summary.questUpperBoundDot(&q);
    for (keys) |k| {
        try std.testing.expect(summary.containsKey(&k));
        var dot: f32 = 0;
        for (0..dim) |d| dot += q[d] * k[d];
        try std.testing.expect(dot <= ub + 1e-5);
    }

    // Streaming token update expands bounds monotonically and preserves upper-bound guarantee.
    const extra = [dim]f32{ 5.0, -4.0, 2.0, -5.0, 3.5, 1.0, -2.0, 6.0 };
    try summary.updateToken(&extra);
    try summary.validate();
    try std.testing.expectEqual(@as(u16, 4), summary.token_count);
    try std.testing.expect(summary.containsKey(&extra));
    const ub2 = try summary.questUpperBoundDot(&q);
    var extra_dot: f32 = 0;
    for (0..dim) |d| extra_dot += q[d] * extra[d];
    try std.testing.expect(extra_dot <= ub2 + 1e-5);
    try std.testing.expect(ub2 >= ub - 1e-5);

    // Reject RoPE-bearing summaries.
    summary.rope_stripped = false;
    try std.testing.expectError(error.RopeMustBeStripped, summary.validate());
    try std.testing.expectError(error.RopeMustBeStripped, summary.questUpperBoundDot(&q));

    // Non-finite dimension in updateToken must fail atomically with zero partial mutation.
    var clean = try kv_offload.SalsLatentSummary.initFromSamples(99, 0, &.{@splat(0)});
    var bad_tok: [dim]f32 = @splat(0);
    bad_tok[0] = 2.0;
    bad_tok[1] = std.math.nan(f32);
    try std.testing.expectError(error.InvalidArgs, clean.updateToken(&bad_tok));
    try std.testing.expectEqual(@as(u16, 1), clean.token_count);
    try std.testing.expectEqual(@as(f32, 0.0), clean.quest_max[0]);
    try std.testing.expectEqual(@as(f32, 0.0), clean.sketch_mean[0]);
}

test "Wave F4 FlashOffloadRing rolling HBM ring enforces SDMA0 and reverse sparse recall" {
    const Ring = kv_offload.FlashOffloadRingType(3, 16);
    const vpage = @import("vpage.zig");

    try std.testing.expectError(error.InvalidSdmaLane, Ring.init(3, 16, 4096, .prefetch));
    try std.testing.expectError(error.InvalidAlignment, Ring.init(3, 16, 4090, .bulk));

    var ring = try Ring.init(3, 16, 4096, .bulk);
    try ring.registerHostPage(0, 10, vpage.NONE);
    try ring.registerHostPage(1, 11, vpage.NONE);
    try ring.registerHostPage(2, 12, vpage.NONE);
    try ring.registerHostPage(3, vpage.NONE, 7); // SSD-only cold page

    // Reject non-SDMA0 lane, missing DMA base VAs, and unaligned VAs without mutating ring state.
    try std.testing.expectError(error.InvalidSdmaLane, ring.admitOrRecall(0, 0x100000, 0x200000, .prefetch));
    try std.testing.expectError(error.NullBufferVa, ring.admitOrRecall(0, 0, 0x200000, .bulk));
    try std.testing.expectError(error.NullBufferVa, ring.admitOrRecall(0, 0x100000, 0, .bulk));
    try std.testing.expectEqual(@as(usize, 0), ring.hbmResidentCount());
    try std.testing.expectEqual(vpage.Tier.ram, ring.lookupReverse(0).?.tier);
    try std.testing.expectError(error.InvalidAlignment, ring.admitOrRecall(0, 0x100080, 0x200000, .bulk));

    const r0 = try ring.admitOrRecall(0, 0x100000, 0x200000, .bulk);
    try std.testing.expectEqual(@as(u32, 0), r0.hbm_slot);
    try std.testing.expectEqual(@as(u64, 4096), r0.sdma_seg.?.nbytes);
    try std.testing.expectEqual(@as(u64, 0x200000 + 10 * 4096), r0.sdma_seg.?.src_va);
    // Retrying while admit is still pending returns a retry SDMA0 copy segment (never a bogus hit).
    const r0_retry = try ring.admitOrRecall(0, 0x100000, 0x200000, .bulk);
    try std.testing.expectEqual(@as(u32, 0), r0_retry.hbm_slot);
    try std.testing.expect(r0_retry.sdma_seg != null);
    try std.testing.expectEqual(@as(u64, 0x200000 + 10 * 4096), r0_retry.sdma_seg.?.src_va);
    // Abort + re-admit verifies failed admissions roll back cleanly and remain retryable.
    try ring.abortAdmit(0);
    try std.testing.expectEqual(@as(usize, 0), ring.hbmResidentCount());
    try std.testing.expectEqual(vpage.Tier.ram, ring.lookupReverse(0).?.tier);
    const r0_re = try ring.admitOrRecall(0, 0x100000, 0x200000, .bulk);
    try ring.completeAdmit(0);
    try ring.pinPage(0, true);

    const r1 = try ring.admitOrRecall(1, 0x100000, 0x200000, .bulk);
    try ring.completeAdmit(1);
    const r2 = try ring.admitOrRecall(2, 0x100000, 0x200000, .bulk);
    try ring.completeAdmit(2);
    try std.testing.expectEqual(@as(usize, 3), ring.hbmResidentCount());

    // Hit on confirmed page 0 does not trigger SDMA0 transfer.
    const hit0 = try ring.admitOrRecall(0, 0x100000, 0x200000, .bulk);
    try std.testing.expectEqual(vpage.Tier.vram, hit0.from_tier);
    try std.testing.expectEqual(@as(?hal.SdmaCopySeg, null), hit0.sdma_seg);

    // SSD-only page 3 MUST require explicit host-DRAM staging before emitting an SDMA0 copy.
    try std.testing.expectError(error.NeedsSsdStage, ring.admitOrRecall(3, 0x100000, 0x200000, .bulk));
    try std.testing.expectEqual(@as(u64, 0), ring.ssd_recalls);
    try ring.stageSsdToHostDram(3, 13);

    // Page 3 (now staged in host DRAM slot 13) skips pinned slot `r0_re.hbm_slot` and evicts unpinned page 1.
    const r3 = try ring.admitOrRecall(3, 0x100000, 0x200000, .bulk);
    try std.testing.expectEqual(r1.hbm_slot, r3.hbm_slot);
    try std.testing.expect(r3.hbm_slot != r0_re.hbm_slot);
    try std.testing.expectEqual(vpage.Tier.ram, r3.from_tier);
    try std.testing.expectEqual(@as(u64, 0x200000 + 13 * 4096), r3.sdma_seg.?.src_va);
    try std.testing.expectEqual(@as(?u32, 1), r3.evicted_logical);
    try ring.completeAdmit(3);

    // Evicted page 1 remains recallable via reverse sparse index back in host DRAM.
    const rev1 = ring.lookupReverse(1).?;
    try std.testing.expectEqual(vpage.Tier.ram, rev1.tier);
    try std.testing.expectEqual(@as(u32, 11), rev1.host_dram_slot);
    try std.testing.expectEqual(vpage.NONE, rev1.hbm_slot);
    try ring.verifyInvariants();

    // Dirty victims must never be silently dropped; concurrent markDirty during in-flight writeback stays dirty!
    try ring.markDirty(2);
    try ring.markDirty(3);
    try std.testing.expectError(error.DirtyVictimRequiresWriteback, ring.admitOrRecall(1, 0x100000, 0x200000, .bulk));
    try std.testing.expect(ring.lookupReverse(2).?.dirty);
    try std.testing.expect(ring.lookupReverse(3).?.dirty);
    const wb = try ring.beginDirtyWriteback(2, 0x100000, 0x200000, .bulk);
    try std.testing.expectEqual(@as(u64, 0x100000 + @as(u64, r2.hbm_slot) * 4096), wb.src_va);
    try std.testing.expectEqual(@as(u64, 0x200000 + 12 * 4096), wb.dst_va);
    // Newer write while writeback is in flight: overlapping beginDirtyWriteback MUST be rejected
    // so older completion cannot clear dirty early.
    try ring.markDirty(2);
    try std.testing.expectError(error.WritebackInProgress, ring.beginDirtyWriteback(2, 0x100000, 0x200000, .bulk));
    try ring.completeWriteback(2);
    try std.testing.expect(ring.lookupReverse(2).?.dirty);
    try std.testing.expectError(error.DirtyVictimRequiresWriteback, ring.admitOrRecall(1, 0x100000, 0x200000, .bulk));
    // Aborting a failed writeback clears wb_in_progress while preserving dirty for retry.
    _ = try ring.beginDirtyWriteback(2, 0x100000, 0x200000, .bulk);
    try std.testing.expectError(error.WritebackInProgress, ring.beginDirtyWriteback(2, 0x100000, 0x200000, .bulk));
    try ring.abortWriteback(2);
    try std.testing.expectError(error.WritebackNotStarted, ring.abortWriteback(2));
    try std.testing.expect(ring.lookupReverse(2).?.dirty);
    // Fresh writeback with no intervening write clears dirty cleanly.
    _ = try ring.beginDirtyWriteback(2, 0x100000, 0x200000, .bulk);
    try ring.completeWriteback(2);
    try std.testing.expect(!ring.lookupReverse(2).?.dirty);
    const r1_wb = try ring.admitOrRecall(1, 0x100000, 0x200000, .bulk);
    try std.testing.expectEqual(@as(?u32, 2), r1_wb.evicted_logical);
    try ring.completeAdmit(1);
    try ring.pinPage(1, true);

    // Pinning all 3 slots blocks further eviction cleanly.
    try ring.pinPage(3, true);
    try std.testing.expectError(error.AllSlotsPinned, ring.admitOrRecall(2, 0x100000, 0x200000, .bulk));
    try std.testing.expectEqual(@as(u64, 1), ring.ssd_recalls);
    try std.testing.expectEqual(@as(u64, 6), ring.dram_recalls);
    try std.testing.expectEqual(@as(u64, 1), ring.hbm_hits);
}

test "Wave F4 TidalDecode refresh cadence and KVTC transform-coded header" {
    var sched = kv_offload.TidalRefreshSchedule{ .refresh_interval = 4, .min_refresh_interval = 2, .max_refresh_interval = 12 };
    try sched.validate();

    // Epoch 1: step 1 full reselect, steps 2..4 persistent reuse, step 5 full reselect.
    try std.testing.expectEqual(kv_offload.TidalRefreshSchedule.Action.full_reselect, sched.nextAction(false));
    try std.testing.expectEqual(kv_offload.TidalRefreshSchedule.Action.reuse_persistent, sched.nextAction(false));
    try std.testing.expectEqual(kv_offload.TidalRefreshSchedule.Action.reuse_persistent, sched.nextAction(false));
    try std.testing.expectEqual(kv_offload.TidalRefreshSchedule.Action.reuse_persistent, sched.nextAction(false));
    try std.testing.expectEqual(kv_offload.TidalRefreshSchedule.Action.full_reselect, sched.nextAction(false));
    try std.testing.expectApproxEqAbs(@as(f64, 60.0), sched.sdmaReloadSavingsPct(), 1e-6);

    // Forced lossless recall overrides reuse immediately.
    try std.testing.expectEqual(kv_offload.TidalRefreshSchedule.Action.full_reselect, sched.nextAction(true));
    try std.testing.expectEqual(@as(u64, 1), sched.forced_recall_refreshes);

    // Adaptive overlap control tightens on low overlap, loosens on high overlap.
    sched.recordSelectionOverlap(32_000);
    try std.testing.expectEqual(@as(u32, 2), sched.refresh_interval);
    sched.recordSelectionOverlap(64_000);
    try std.testing.expectEqual(@as(u32, 4), sched.refresh_interval);
    // Overflow guard at maxInt(u32).
    var max_sched = kv_offload.TidalRefreshSchedule{
        .refresh_interval = std.math.maxInt(u32),
        .min_refresh_interval = 2,
        .max_refresh_interval = std.math.maxInt(u32),
    };
    try max_sched.validate();
    max_sched.recordSelectionOverlap(64_000);
    try std.testing.expectEqual(std.math.maxInt(u32), max_sched.refresh_interval);

    // KVTC header layout, CRC32 check, and compression stats.
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(kv_offload.KvtcBlockHeader));
    const payload = "kvtc-transform-coded-cold-slab";
    const scale_bits: u16 = @bitCast(@as(f16, 0.25));
    var hdr = try kv_offload.KvtcBlockHeader.initHeader(17, .hadamard_int8, 4096, 1024, 32, true, scale_bits, payload);
    try hdr.validate();
    try std.testing.expectEqual(scale_bits, hdr.scale_f16_bits);
    try std.testing.expect(hdr.hasLosslessResidual());
    try std.testing.expectEqual(@as(u32, 3072), hdr.bytesSaved());
    try std.testing.expectEqual(@as(u32, 400), hdr.compressionRatioX100());
    try std.testing.expect(hdr.verifyPayloadCrc(payload));
    try std.testing.expect(!hdr.verifyPayloadCrc("corrupted-payload-bytes-------"));
    // Reject zero, NaN, and Inf scales on Hadamard-scaled headers.
    try std.testing.expectError(error.InvalidQuantScale, kv_offload.KvtcBlockHeader.initHeader(17, .hadamard_int8, 4096, 1024, 32, true, 0, payload));
    try std.testing.expectError(error.InvalidQuantScale, kv_offload.KvtcBlockHeader.initHeader(17, .hadamard_int8, 4096, 1024, 32, true, 0x7E00, payload));
    try std.testing.expectError(error.InvalidQuantScale, kv_offload.KvtcBlockHeader.initHeader(17, .hadamard_int8, 4096, 1024, 32, true, 0x7C00, payload));
    var bad_scale_hdr = hdr;
    bad_scale_hdr.scale_f16_bits = 0;
    try std.testing.expectError(error.InvalidQuantScale, bad_scale_hdr.validate());
    bad_scale_hdr.scale_f16_bits = 0x7E00; // FP16 NaN
    try std.testing.expectError(error.InvalidQuantScale, bad_scale_hdr.validate());
    bad_scale_hdr.scale_f16_bits = 0x7C00; // FP16 +Inf
    try std.testing.expectError(error.InvalidQuantScale, bad_scale_hdr.validate());
    hdr.magic = 0xDEAD_BEEF;
    try std.testing.expectError(error.InvalidHeader, hdr.validate());
}

test "Wave F4 RadixTree HeadBudgetProfile, ChunkKV cohesion, ArkVale tombstones, SpotlightPin, and CacheBlend" {
    const allocator = std.testing.allocator;
    const vpage = @import("vpage.zig");

    // 1. Ada-KV + HeadKV head-wise budget profile conserves exact block total.
    var prof = try RadixMod.HeadBudgetProfile.initUniform(8, 100, 4);
    try prof.setHeadClass(0, .sink);
    try prof.setHeadClass(1, .retrieval);
    try prof.setHeadClass(2, .reasoning);
    try prof.allocate();
    var sum: u32 = 0;
    for (0..8) |h| {
        const b = prof.budgetForHead(@intCast(h));
        try std.testing.expect(b >= 4);
        sum += b;
    }
    try std.testing.expectEqual(@as(u32, 100), sum);
    try std.testing.expect(prof.budgetForHead(0) > prof.budgetForHead(1));
    try std.testing.expect(prof.budgetForHead(1) > prof.budgetForHead(2));
    try std.testing.expect(prof.budgetForHead(2) > prof.budgetForHead(7));

    // 2. ChunkKV cohesion + SpotlightPinHook + ArkVale RecallableTombstoneTable on RadixTree.
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 16, 256, 1, 16);
    defer pager.deinit();
    var tree = RadixMod.RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAll(&pager);
    tree.protected_vram_pct = 10;

    var prompt: [32]u32 = undefined; // 2 blocks (chunk 7)
    var other: [16]u32 = undefined;
    for (0..32) |i| prompt[i] = @intCast(5000 + i);
    for (0..16) |i| other[i] = @intCast(6000 + i);

    try pager.ensureRangeAllLayers(0, 0, 32);
    const leaf_id = (try tree.insertFromSeq(&pager, 0, &prompt, null)).?;
    const root_id = tree.nodes.items[leaf_id].parent.?;
    try tree.markSemanticChunk(&.{ root_id, leaf_id }, 7);
    try std.testing.expectEqual(@as(usize, 2), tree.chunkMemberCount(7));

    // Pin root via SpotlightPinHook (reusing node.protected): prevents mid-chunk orphan eviction of leaf!
    var hook = RadixMod.SpotlightPinHook{};
    try std.testing.expectEqual(@as(usize, 1), hook.pinSpan(&tree, &.{root_id}));
    try std.testing.expect(RadixMod.SpotlightPinHook.isPinned(&tree, root_id));
    pager.freeSequence(0);

    // Insert another unpinned block to trigger protected-cap enforcement; root must stay spotlight-pinned.
    try pager.ensureRangeAllLayers(1, 0, 16);
    const other_id = (try tree.insertFromSeq(&pager, 1, &other, null)).?;
    pager.freeSequence(1);
    _ = tree.matchPrefix(&other);
    try std.testing.expect(tree.nodes.items[root_id].protected);
    try std.testing.expect(tree.nodes.items[root_id].spotlight_pinned);

    // Leaf cannot be evicted while sibling root is spotlight-pinned (only `other_id` may evict).
    try std.testing.expectEqual(@as(usize, 1), tree.evictLru(&pager, 3));
    try std.testing.expect(!tree.nodes.items[other_id].alive);
    try std.testing.expect(tree.nodes.items[leaf_id].alive);
    try std.testing.expectEqual(@as(usize, 0), tree.evictSemanticChunk(&pager, null, 7, null));

    // Unpin root -> hit_count < 2 restores protected = false, then atomic chunk eviction clears both!
    try std.testing.expectEqual(@as(usize, 1), hook.unpinSpan(&tree, &.{root_id}));
    try std.testing.expect(!tree.nodes.items[root_id].protected);

    // Record ArkVale tombstone: non-owning borrowed slot MUST NOT be marked losslessly recallable;
    // only owned retained backing slots are eligible for lossless recall under exact causal key.
    var tombstones = RadixMod.RecallableTombstoneTable{};
    try tree.recordTombstoneForNode(&tombstones, leaf_id, 0xCAFE_1234, 9, .ram);
    const blk_tokens: *const [RadixMod.BLOCK_SIZE]u32 = @ptrCast(prompt[16..32].ptr);
    const leaf_node = &tree.nodes.items[leaf_id];
    const leaf_pos: u32 = @as(u32, leaf_node.depth) * @as(u32, RadixMod.BLOCK_SIZE);
    try std.testing.expectEqual(@as(?RadixMod.RecallableTombstone, null), tombstones.recallByTokens(blk_tokens, 0, leaf_pos, leaf_node.context_hash));
    try std.testing.expectEqual(@as(?RadixMod.RecallableTombstone, null), tombstones.findByDigest(0xCAFE_1234));

    // Unbacked tombstone (.none) is never returned for lossless recall.
    try tree.recordTombstoneForNode(&tombstones, root_id, 0xBAD0_0001, vpage.NONE, .none);
    try std.testing.expectEqual(@as(?RadixMod.RecallableTombstone, null), tombstones.findByDigest(0xBAD0_0001));

    try std.testing.expectEqual(@as(usize, 2), tree.evictSemanticChunk(&pager, null, 7, null));
    try std.testing.expectEqual(@as(usize, 16), pager.freeBlocksRemaining(0));

    // 3. CacheBlend selective-recompute dirty mask on ChunkReuseIndex hits + position overflow guard.
    var idx = try RadixMod.ChunkReuseIndex.init(8);
    var c0: [RadixMod.BLOCK_SIZE]u32 = undefined;
    var c1: [RadixMod.BLOCK_SIZE]u32 = undefined;
    var c2: [RadixMod.BLOCK_SIZE]u32 = undefined;
    for (0..RadixMod.BLOCK_SIZE) |i| {
        c0[i] = @intCast(10 + i);
        c1[i] = @intCast(50 + i);
        c2[i] = @intCast(90 + i);
    }
    const ctx0: u64 = 0;
    const ctx1 = RadixMod.ChunkReuseIndex.chainContextHash(ctx0, &c0, 0);
    const ctx2 = RadixMod.ChunkReuseIndex.chainContextHash(ctx1, &c1, 0);
    _ = idx.insert(&c0, 0, 0, ctx0, 1, vpage.NONE, .vram, 1, 0);
    _ = idx.insert(&c1, 0, 16, ctx1, 2, vpage.NONE, .vram, 1, 1);
    _ = idx.insert(&c2, 0, 32, ctx2, 3, vpage.NONE, .vram, 1, 2);

    var seq: [3 * RadixMod.BLOCK_SIZE]u32 = undefined;
    @memcpy(seq[0..16], &c0);
    @memcpy(seq[16..32], &c1);
    @memcpy(seq[32..48], &c2);
    const div_scores = [_]u16{ 100, 40_000, 200 };
    const blend = idx.scanReusableChunksWithBlend(&seq, 0, 0, 0, &div_scores, 16_384);
    try std.testing.expectEqual(@as(usize, 3), blend.matched_chunks);
    try std.testing.expectEqual(@as(usize, 1), blend.recomputed_chunks);
    try std.testing.expect(!blend.dirty_mask.isDirty(0));
    try std.testing.expect(blend.dirty_mask.isDirty(1));
    try std.testing.expect(!blend.dirty_mask.isDirty(2));
    try std.testing.expectEqual(@as(usize, 2), blend.dirty_mask.cleanCount());
    try std.testing.expect(!blend.dirty_mask.needsFullRecompute());

    // Position overflow marks all unscanned tail chunks dirty (never clean).
    const ovf_blend = idx.scanReusableChunksWithBlend(&seq, 0, std.math.maxInt(u32) - 15, 0, &.{}, 0);
    try std.testing.expectEqual(@as(usize, 0), ovf_blend.dirty_mask.cleanCount());
    try std.testing.expectEqual(@as(usize, 3), ovf_blend.recomputed_chunks);
    try std.testing.expect(ovf_blend.dirty_mask.needsFullRecompute());

    // >64-block sequences explicitly report unscanned tail chunks for recomputation.
    var long_seq: [67 * RadixMod.BLOCK_SIZE]u32 = undefined;
    for (&long_seq, 0..) |*t, i| t.* = @intCast(2000 + i);
    const long_blend = idx.scanReusableChunksWithBlend(&long_seq, 0, 0, 0, &.{}, 0);
    try std.testing.expect(long_blend.hasTruncatedTail());
    try std.testing.expectEqual(@as(usize, 3), long_blend.truncated_tail_chunks);
    try std.testing.expectEqual(@as(usize, 67), long_blend.recomputed_chunks);
    try std.testing.expect(long_blend.dirty_mask.isDirty(64));
    try std.testing.expect(long_blend.dirty_mask.isDirty(66));

    // Updating an existing causal chunk key with identical backing returns evicted == null;
    // updating with a different phys_block/offload_slot/tier returns the prior entry for release.
    const same_upd = idx.insert(&c0, 0, 0, ctx0, 1, vpage.NONE, .vram, 2, 0);
    try std.testing.expect(same_upd.updated);
    try std.testing.expect(same_upd.evicted == null);
    const diff_upd = idx.insert(&c0, 0, 0, ctx0, 99, 7, .ram, 3, 0);
    try std.testing.expect(diff_upd.updated);
    try std.testing.expectEqual(@as(u32, 1), diff_upd.evicted.?.phys_block);
    try std.testing.expectEqual(@as(u32, vpage.NONE), diff_upd.evicted.?.offload_slot);
    try std.testing.expectEqual(vpage.Tier.vram, diff_upd.evicted.?.tier);
}

test "Wave F4 SparseKvRing ECHO prefetch, RetroInfer centroids, and DirectKV RDNA1-vs-RDNA3 gate" {
    const sparse = @import("sparse_kv_ring.zig");
    const arch_spec = @import("../gpu/arch_spec.zig");

    // 1. ECHO graph-compatible fixed-slot lossless prefetch queue.
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(sparse.EchoPrefetchDesc));
    var q = sparse.EchoSparsePrefetchQueueType(2).init();
    try std.testing.expectError(error.LosslessPrefetchRequired, q.enqueue(.{
        .owner_idx = 0,
        .host_block_id = 1,
        .byte_len = 4096,
        .lossless_required = 0,
    }));
    const s0 = try q.enqueue(.{ .owner_idx = 0, .layer_idx = 1, .host_block_id = 10, .byte_len = 4096, .query_id = 7, .epoch = 1 });
    const s0_dup = try q.enqueue(.{ .owner_idx = 0, .layer_idx = 1, .host_block_id = 10, .byte_len = 4096, .query_id = 7, .epoch = 1 });
    try std.testing.expectEqual(s0, s0_dup);
    try std.testing.expectEqual(@as(u64, 1), q.dedup_hits);

    const s1 = try q.enqueue(.{ .owner_idx = 0, .layer_idx = 1, .host_block_id = 11, .byte_len = 4096, .scope = @intFromEnum(sparse.EchoScope.inter_query) });
    // Queue is saturated: MUST error instead of silently dropping distinct lossless request.
    try std.testing.expectError(error.QueueFull, q.enqueue(.{ .owner_idx = 0, .layer_idx = 1, .host_block_id = 12, .byte_len = 4096 }));

    try q.markInflight(s0, 5);
    try q.markReady(s0);
    try q.markReady(s1);
    try std.testing.expectEqual(@as(usize, 2), q.readyCount());
    const p0 = q.popReady().?;
    try std.testing.expectEqual(@as(u32, 10), p0.host_block_id);
    try std.testing.expectEqual(@as(u32, 5), p0.ring_slot_id);
    const p1 = q.popReady().?;
    try std.testing.expectEqual(@as(u32, 11), p1.host_block_id);
    try std.testing.expectEqual(@as(usize, 0), q.pendingCount());

    // 2. RetroInfer / RetrievalAttention centroid index meta.
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(sparse.CentroidSlotDesc));
    const meta = sparse.CentroidIndexMeta{
        .owner_idx = 0,
        .centroid_dim = 64,
        .elem_bytes = 2,
        .blocks_per_cluster = 16,
        .wave_buffer_slots = 32,
        .gpu_cache_clusters = 8,
        .total_clusters = 100,
    };
    try meta.validate();
    try std.testing.expectEqual(@as(usize, 128), meta.centroidVecBytes());
    try std.testing.expectEqual(@as(u64, 128 * 100), try meta.totalIndexBytes());
    try std.testing.expectEqual(@as(u64, 128 * 10), try meta.clusterByteOffset(10));
    try std.testing.expect(meta.clusterFitsGpuCache(7));
    try std.testing.expect(!meta.clusterFitsGpuCache(8));
    try std.testing.expectEqual(@as(u32, 4), meta.waveBufferCount());
    try std.testing.expectApproxEqAbs(@as(f32, 14.0), sparse.scoreCentroidDot(&.{ 1, 2, 3 }, &.{ 1, 2, 3 }), 1e-6);

    // 3. DirectKV zero-copy gate: RDNA1 (l3=0) vs RDNA3 (96 MiB L3) vs RDNA2 (128 MiB L3).
    const rdna1 = arch_spec.specFor(.gfx1011);
    const rdna3 = arch_spec.specFor(.gfx1100);
    const rdna2 = arch_spec.specFor(.gfx1030);
    try std.testing.expectEqual(@as(u32, 0), rdna1.l3_infinity_cache_mb);
    try std.testing.expectEqual(@as(u32, 96), rdna3.l3_infinity_cache_mb);

    // RDNA1 allows tiny cold reads only; rejects reuse and >= 64 KiB transfers to protect PCIe.
    try std.testing.expect(sparse.shouldUseDirectZeroCopy(rdna1, 8 * 1024, false));
    try std.testing.expect(!sparse.shouldUseDirectZeroCopy(rdna1, 64 * 1024, false));
    try std.testing.expect(!sparse.shouldUseDirectZeroCopy(rdna1, 8 * 1024, true));

    // RDNA3 (96 MiB L3) exploits L3 reuse up to 24 MiB (25% of L3) and rejects > 24 MiB.
    try std.testing.expect(sparse.shouldUseDirectZeroCopy(rdna3, 16 * 1024 * 1024, true));
    try std.testing.expect(!sparse.shouldUseDirectZeroCopy(rdna3, 32 * 1024 * 1024, true));
    try std.testing.expect(sparse.shouldUseDirectZeroCopy(rdna2, 32 * 1024 * 1024, true));
    try std.testing.expect(!sparse.shouldUseDirectZeroCopy(rdna2, 48 * 1024 * 1024, true));
    try std.testing.expect(!sparse.shouldUseDirectZeroCopy(rdna3, 0, true));
}

test "Wave F4 Engram multi-layer lookahead coalescing, NUMA hint, and adaptive io_uring MADVISE" {
    const engram = @import("engram_prefetch.zig");
    const allocator = std.testing.allocator;

    try std.testing.expectEqual(@as(u8, 1), engram.clampLookaheadLayers(0));
    try std.testing.expectEqual(@as(u8, 3), engram.clampLookaheadLayers(3));
    try std.testing.expectEqual(@as(u8, 4), engram.clampLookaheadLayers(9));

    // Adaptive io_uring strategy switches mmap-backed runs to MADVISE under host memory pressure.
    try std.testing.expectEqual(engram.IoUringStrategy.read, engram.selectIoUringStrategy(50, 80, true));
    try std.testing.expectEqual(engram.IoUringStrategy.madvise, engram.selectIoUringStrategy(85, 80, true));
    try std.testing.expectEqual(engram.IoUringStrategy.read, engram.selectIoUringStrategy(95, 80, false));

    const desc = engram.EngramTableDesc{ .fd = 0, .total_rows = 64, .row_bytes = 2048 };
    const shards = [_]?engram.RankShardDesc{.{
        .desc = desc,
        .row_start = 0,
        .row_count = 64,
        .local_file_offset = 0,
        .local_byte_len = 64 * 2048,
    }};
    // Layer 1 requests rows [0, 1] (page 0), layer 14 requests rows [2, 3] (page 1),
    // layer 20 requests rows [4, 5] (page 2). With lookahead_layers=2, only first 2 merge!
    const reqs = [_]engram.LayerLookaheadReq{
        .{ .table_idx = 0, .layer_idx = 1, .global_rows = &.{ 0, 1 } },
        .{ .table_idx = 0, .layer_idx = 14, .global_rows = &.{ 2, 3 } },
        .{ .table_idx = 0, .layer_idx = 20, .global_rows = &.{ 4, 5 } },
    };
    const p2 = try engram.planMultiLayerPageRunsWithStats(allocator, &shards, &reqs, 2, 4096, 64);
    defer allocator.free(p2.runs);
    try std.testing.expectEqual(@as(usize, 1), p2.runs.len);
    try std.testing.expectEqual(@as(usize, 8192), p2.runs[0].byte_len);
    try std.testing.expectEqual(@as(u64, 3), p2.coalesced_spans);

    const p4 = try engram.planMultiLayerPageRunsWithStats(allocator, &shards, &reqs, 4, 4096, 64);
    defer allocator.free(p4.runs);
    try std.testing.expectEqual(@as(usize, 1), p4.runs.len);
    try std.testing.expectEqual(@as(usize, 12_288), p4.runs[0].byte_len);
    try std.testing.expectEqual(@as(u64, 5), p4.coalesced_spans);

    // Worker propagates preferred_numa_node and honors host_memory_pressure_override_pct.
    const w = try engram.EngramPrefetchWorker.init(allocator, std.testing.io, .{
        .enabled = false,
        .lookahead_layers = 3,
        .preferred_numa_node = 1,
        .memory_pressure_madvise_pct = 75,
        .host_memory_pressure_override_pct = 82,
    });
    defer w.deinit();
    try std.testing.expectEqual(@as(?u16, 1), w.preferredNumaNode());
    try std.testing.expectEqual(@as(?u16, 1), w.snapshotStats().numa_node_hint);
    try std.testing.expectEqual(@as(u64, 0), w.snapshotStats().bytes_prefetched);
    try std.testing.expectEqual(@as(u64, 0), w.snapshotStats().bytes_advised);
    try std.testing.expectEqual(engram.IoUringStrategy.madvise, w.activeIoUringStrategy(true));
    try std.testing.expectEqual(engram.IoUringStrategy.read, w.activeIoUringStrategy(false));
}

test "Wave F4 regression: evictSemanticChunk retains tombstone RAM backing without recycled-slot corruption" {
    const allocator = std.testing.allocator;
    const vpage = @import("vpage.zig");

    const blk_bytes: usize = 256;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 8, 128, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [1][]u8 = .{try allocator.alloc(u8, 8 * blk_bytes)};
    defer allocator.free(layer_vram[0]);
    @memset(layer_vram[0], 0);

    var store = try kv_offload.KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 1,
        .num_ram_slots = 4,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    var tree = RadixMod.RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAllWithOffload(&pager, &store);

    var p_chunk: [16]u32 = undefined;
    var p_other: [16]u32 = undefined;
    for (0..16) |i| {
        p_chunk[i] = @intCast(7100 + i);
        p_other[i] = @intCast(8200 + i);
    }

    try pager.ensureRangeAllLayers(0, 0, 16);
    const pb0 = pager.host_tables[0][0];
    fillKvPattern(layer_vram[0][@as(usize, pb0) * blk_bytes ..][0..blk_bytes], 0, 0, 0xABCD_0001);
    const chunk_nid = (try tree.insertFromSeq(&pager, 0, &p_chunk, null)).?;
    try tree.markSemanticChunk(&.{chunk_nid}, 11);
    pager.freeSequence(0);

    // Demote chunk node into Host RAM, then evict semantic chunk with a tombstone table.
    try std.testing.expectEqual(@as(usize, 1), try tree.demoteLruToOffload(&pager, &store, 1));
    try std.testing.expectEqual(vpage.Tier.ram, tree.nodes.items[chunk_nid].tier);
    const orig_ram_slot = tree.nodes.items[chunk_nid].offload_slot;
    try std.testing.expectEqual(@as(usize, 3), store.freeRamSlots());

    var tombstones = RadixMod.RecallableTombstoneTable{};
    defer tombstones.releaseAll(&store) catch {};
    try std.testing.expectEqual(@as(usize, 1), tree.evictSemanticChunk(&pager, &store, 11, &tombstones));
    // Backing slot MUST remain reserved by the tombstone (not returned to free list!).
    try std.testing.expectEqual(@as(usize, 3), store.freeRamSlots());
    // clear() and releaseAll(null) MUST refuse to drop tombstones that still own backing slots!
    try std.testing.expectError(error.OwnedBackingPresent, tombstones.clear());
    try std.testing.expectError(error.StoreRequired, tombstones.releaseAll(null));
    try std.testing.expectEqual(@as(usize, 1), tombstones.len());

    // Allocate & demote a DIFFERENT block -> MUST NOT recycle `orig_ram_slot`!
    try pager.ensureRangeAllLayers(1, 0, 16);
    const max_l = pager.maxLogicalBlocksForLayer(0);
    const pb1 = pager.host_tables[0][1 * max_l + 0];
    fillKvPattern(layer_vram[0][@as(usize, pb1) * blk_bytes ..][0..blk_bytes], 0, 1, 0xDEAD_9999);
    const other_nid = (try tree.insertFromSeq(&pager, 1, &p_other, null)).?;
    pager.freeSequence(1);
    try std.testing.expectEqual(@as(usize, 1), try tree.demoteLruToOffload(&pager, &store, 1));
    try std.testing.expect(tree.nodes.items[other_nid].offload_slot != orig_ram_slot);
    try std.testing.expectEqual(@as(usize, 2), store.freeRamSlots());

    // Recall tombstone with exact causal identity (position=0, context_hash=0); mismatched causal key MUST miss.
    const tok_ptr: *const [RadixMod.BLOCK_SIZE]u32 = @ptrCast(p_chunk[0..RadixMod.BLOCK_SIZE].ptr);
    try std.testing.expectEqual(@as(?RadixMod.RecallableTombstone, null), tombstones.peekByTokens(tok_ptr, 0, 16, 0));
    try std.testing.expectEqual(@as(?RadixMod.RecallableTombstone, null), tombstones.peekByTokens(tok_ptr, 0, 0, 0xDEAD_BEEF));
    const recalled = tombstones.takeByTokens(tok_ptr, 0, 0, 0).?;
    try std.testing.expectEqual(orig_ram_slot, recalled.offload_slot);
    try std.testing.expectEqual(vpage.Tier.ram, recalled.prior_tier);
    try std.testing.expect(recalled.lossless_backed);
    try std.testing.expect(checkKvPattern(store.ramSlotSlice(recalled.offload_slot).?[0..blk_bytes], 0, 0, 0xABCD_0001));
    store.freeRamSlot(recalled.offload_slot);
    try std.testing.expectEqual(@as(usize, 3), store.freeRamSlots());

    // Second recall misses cleanly (consumed), and clearing tree + tombstones leaks zero slots.
    try std.testing.expectEqual(@as(?RadixMod.RecallableTombstone, null), tombstones.recallByTokens(tok_ptr, 0, 0, 0));
    _ = tree.clearAllWithOffload(&pager, &store);
    try std.testing.expectEqual(@as(usize, 4), store.freeRamSlots());
}

test "Wave F4 regression: SpotlightPinHook excludes pinned spans from offload demotion and RAM->disk spill" {
    const allocator = std.testing.allocator;
    const vpage = @import("vpage.zig");

    const blk_bytes: usize = 256;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 8, 128, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [1][]u8 = .{try allocator.alloc(u8, 8 * blk_bytes)};
    defer allocator.free(layer_vram[0]);
    @memset(layer_vram[0], 0);

    var store = try kv_offload.KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 1,
        .num_ram_slots = 4,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    var tree = RadixMod.RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAllWithOffload(&pager, &store);

    var p_pin: [16]u32 = undefined;
    var p_cold: [16]u32 = undefined;
    for (0..16) |i| {
        p_pin[i] = @intCast(9100 + i);
        p_cold[i] = @intCast(9500 + i);
    }

    // Insert oldest block and pin it with SpotlightPinHook (reusing `protected`).
    try pager.ensureRangeAllLayers(0, 0, 16);
    const pin_id = (try tree.insertFromSeq(&pager, 0, &p_pin, null)).?;
    pager.freeSequence(0);
    var hook = RadixMod.SpotlightPinHook{};
    try std.testing.expectEqual(@as(usize, 1), hook.pinSpan(&tree, &.{pin_id}));

    // Insert a newer unpinned block (also hit twice -> `protected = true`, `spotlight_pinned = false`).
    try pager.ensureRangeAllLayers(1, 0, 16);
    const prot_id = (try tree.insertFromSeq(&pager, 1, &p_cold, null)).?;
    pager.freeSequence(1);
    _ = tree.matchPrefix(&p_cold);

    // Ask to demote 2 blocks: MUST skip `pin_id` (even though it's the oldest prot_tail entry!)
    // and demote ONLY `prot_id`.
    const dem1 = try tree.demoteLruToOffload(&pager, &store, 2);
    try std.testing.expectEqual(@as(usize, 1), dem1);
    try std.testing.expectEqual(vpage.Tier.vram, tree.nodes.items[pin_id].tier);
    try std.testing.expectEqual(vpage.Tier.ram, tree.nodes.items[prot_id].tier);

    // Requesting further demotion with only `pin_id` left in VRAM MUST demote 0 blocks.
    try std.testing.expectEqual(@as(usize, 0), try tree.demoteLruToOffload(&pager, &store, 1));
    try std.testing.expectEqual(vpage.Tier.vram, tree.nodes.items[pin_id].tier);

    // Unpinning allows normal demotion again.
    try std.testing.expectEqual(@as(usize, 1), hook.unpinSpan(&tree, &.{pin_id}));
    try std.testing.expectEqual(@as(usize, 1), try tree.demoteLruToOffload(&pager, &store, 1));
    try std.testing.expectEqual(vpage.Tier.ram, tree.nodes.items[pin_id].tier);

    // Regression: a previously-hit (hit_count >= 2) node demoted from protected (`protected == false`)
    // must restore `protected == false` and exact `protected_vram_count` upon spotlight unpin.
    var p_dem: [16]u32 = undefined;
    for (0..16) |i| p_dem[i] = @intCast(9800 + i);
    try pager.ensureRangeAllLayers(0, 0, 16);
    const dem_id = (try tree.insertFromSeq(&pager, 0, &p_dem, null)).?;
    pager.freeSequence(0);
    _ = tree.matchPrefix(&p_dem); // hit_count >= 2 -> protected = true
    try std.testing.expect(tree.nodes.items[dem_id].hit_count >= 2);
    // Simulate SLRU cap demotion clearing `protected` while `hit_count` remains >= 2.
    tree.nodes.items[dem_id].protected = false;
    if (tree.protected_vram_count > 0) tree.protected_vram_count -= 1;
    const prot_before = tree.protected_vram_count;
    try std.testing.expectEqual(@as(usize, 1), hook.pinSpan(&tree, &.{dem_id}));
    try std.testing.expect(tree.nodes.items[dem_id].protected);
    try std.testing.expectEqual(prot_before + 1, tree.protected_vram_count);
    try std.testing.expectEqual(@as(usize, 1), hook.unpinSpan(&tree, &.{dem_id}));
    try std.testing.expect(!tree.nodes.items[dem_id].protected);
    try std.testing.expectEqual(prot_before, tree.protected_vram_count);
}

test "Wave F4 regression: evictUniformLru honors spotlight pins and evictSemanticChunk preflights external children" {
    const allocator = std.testing.allocator;

    // 1. evictUniformLru skips spotlight-pinned nodes even when ref_count == 1.
    const PoolHarness = struct {
        free: [4]u32 = .{ 3, 2, 1, 0 },
        free_len: usize = 4,
        refs: [4]u32 = @splat(0),

        fn allocBlk(self: *@This()) u32 {
            self.free_len -= 1;
            const b = self.free[self.free_len];
            self.refs[b] = 1;
            return b;
        }
        fn release(ctx: *anyopaque, blk: u32) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.refs[blk] > 0) self.refs[blk] -= 1;
            if (self.refs[blk] == 0) {
                self.free[self.free_len] = blk;
                self.free_len += 1;
            }
        }
        fn pool(self: *@This()) RadixMod.UniformBlockPool {
            return .{ .ctx = self, .ref_counts = &self.refs, .releaseFn = release };
        }
    };

    var h = PoolHarness{};
    var utree = RadixMod.RadixTree.initWithLayers(allocator, &.{0});
    defer utree.deinit();

    var p_pin: [16]u32 = undefined;
    var p_free: [16]u32 = undefined;
    for (0..16) |i| {
        p_pin[i] = @intCast(3100 + i);
        p_free[i] = @intCast(3200 + i);
    }
    const b_pin = [_]u32{h.allocBlk()};
    const b_free = [_]u32{h.allocBlk()};
    const u_pin_id = (try utree.insertUniformBlocks(h.pool(), &b_pin, &p_pin, null)).?;
    const u_free_id = (try utree.insertUniformBlocks(h.pool(), &b_free, &p_free, null)).?;
    PoolHarness.release(&h, b_pin[0]);
    PoolHarness.release(&h, b_free[0]);

    var hook = RadixMod.SpotlightPinHook{};
    try std.testing.expectEqual(@as(usize, 1), hook.pinSpan(&utree, &.{u_pin_id}));

    // Requesting eviction of 2 leaves evicts only `u_free_id`, preserving `u_pin_id`.
    try std.testing.expectEqual(@as(usize, 1), utree.evictUniformLru(h.pool(), 2, null, null));
    try std.testing.expect(utree.nodes.items[u_pin_id].alive);
    try std.testing.expect(!utree.nodes.items[u_free_id].alive);
    try std.testing.expectEqual(@as(usize, 0), utree.clearUniformAll(h.pool()));
    try std.testing.expectEqual(@as(usize, 1), hook.unpinSpan(&utree, &.{u_pin_id}));
    try std.testing.expectEqual(@as(usize, 1), utree.clearUniformAll(h.pool()));
    try std.testing.expectEqual(@as(usize, 4), h.free_len);

    // 2. evictSemanticChunk preflights external children before detaching any member.
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 16, 256, 1, 16);
    defer pager.deinit();
    var ctree = RadixMod.RadixTree.initWithLayers(allocator, &.{0});
    defer ctree.deinit();
    defer _ = ctree.clearAll(&pager);

    // Branching prompts share root block `n0`:
    //   n0 -> leaf_a (chunk 21)
    //   n0 -> ext_child (outside chunk 21)
    var branch_a: [32]u32 = undefined;
    var branch_b: [32]u32 = undefined;
    for (0..32) |i| {
        branch_a[i] = if (i < 16) @intCast(4100 + i) else @intCast(4200 + i);
        branch_b[i] = if (i < 16) @intCast(4100 + i) else @intCast(4300 + i);
    }
    try pager.ensureRangeAllLayers(0, 0, 32);
    const leaf_a = (try ctree.insertFromSeq(&pager, 0, &branch_a, null)).?;
    const n0 = ctree.nodes.items[leaf_a].parent.?;
    pager.freeSequence(0);

    try pager.ensureRangeAllLayers(1, 0, 32);
    const ext_child = (try ctree.insertFromSeq(&pager, 1, &branch_b, null)).?;
    pager.freeSequence(1);

    try ctree.markSemanticChunk(&.{ n0, leaf_a }, 21);
    try std.testing.expectEqual(@as(usize, 2), ctree.chunkMemberCount(21));

    // Must evict 0 nodes (not partial-evict `leaf_a` while `n0` has external child `ext_child`).
    try std.testing.expectEqual(@as(usize, 0), ctree.evictSemanticChunk(&pager, null, 21, null));
    try std.testing.expect(ctree.nodes.items[n0].alive);
    try std.testing.expect(ctree.nodes.items[leaf_a].alive);
    try std.testing.expect(ctree.nodes.items[ext_child].alive);
    try std.testing.expectEqual(@as(usize, 2), ctree.chunkMemberCount(21));

    // Promote `leaf_a` to protected so `evictLru(1)` deterministically pops `ext_child` from prob_tail.
    _ = ctree.matchPrefix(&branch_a);
    try std.testing.expectEqual(@as(usize, 1), ctree.evictLru(&pager, 1));
    try std.testing.expect(!ctree.nodes.items[ext_child].alive);
    try std.testing.expectEqual(@as(usize, 2), ctree.evictSemanticChunk(&pager, null, 21, null));
    try std.testing.expectEqual(@as(usize, 16), pager.freeBlocksRemaining(0));
}

test "Wave F4 regression: non-owning tombstone overwrite preserves owned backing slots" {
    const allocator = std.testing.allocator;
    const vpage = @import("vpage.zig");

    var store = try kv_offload.KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = 256,
        .num_tracked_layers = 1,
        .num_ram_slots = 4,
    });
    defer store.deinit();

    const owned_slot = try store.allocRamSlot();
    try std.testing.expectEqual(@as(usize, 3), store.freeRamSlots());

    var tb = RadixMod.RecallableTombstoneTable{};
    defer tb.releaseAll(&store) catch {};

    var owned_node = RadixMod.RadixNode{
        .id = 0,
        .parent = null,
        .tokens = @splat(42),
        .block_hash = 0x1111,
        .child_count = 0,
        .last_used_tick = 1,
        .pinned_snapshot_slot = null,
        .alive = true,
    };
    try std.testing.expect(tb.recordRetainingSlot(&owned_node, 0xAAAA_BBBB, owned_slot, .ram, 1, &store));

    // Fill the remaining slots with non-owning digests so write_cursor wraps back to slot 0.
    for (1..RadixMod.MAX_RECALLABLE_TOMBSTONES) |i| {
        var tmp = owned_node;
        tmp.tokens = @splat(@intCast(1000 + i));
        tmp.block_hash = @intCast(2000 + i);
        tb.record(&tmp, @intCast(3000 + i), @intCast(i), .ram, @intCast(i + 1));
    }
    try std.testing.expectEqual(@as(usize, 0), tb.write_cursor);

    // Non-owning overwrite MUST skip owned slot 0 and preserve its backing slot intact.
    var extra = owned_node;
    extra.tokens = @splat(9999);
    extra.block_hash = 0x9999;
    tb.record(&extra, 0x9999_0000, 77, .ram, 999);

    try std.testing.expect(tb.entries[0].valid);
    try std.testing.expect(tb.entries[0].owns_backing);
    try std.testing.expectEqual(owned_slot, tb.entries[0].offload_slot);
    try std.testing.expectEqual(@as(u64, 0xAAAA_BBBB), tb.entries[0].summary_digest);
    try std.testing.expectEqual(vpage.Tier.ram, tb.entries[0].prior_tier);
    try std.testing.expectEqual(@as(usize, 3), store.freeRamSlots());

    // releaseAll(&store) returns the preserved owned slot cleanly with zero leaks.
    try tb.releaseAll(&store);
    try std.testing.expectEqual(@as(usize, 4), store.freeRamSlots());

    // When every slot is owned and store_opt == null, non-owning record() drops nothing
    // and releaseAll(null) refuses without discarding ownership.
    for (0..RadixMod.MAX_RECALLABLE_TOMBSTONES) |i| {
        var tmp = owned_node;
        tmp.tokens = @splat(@intCast(5000 + i));
        tmp.block_hash = @intCast(6000 + i);
        try std.testing.expect(tb.recordRetainingSlot(&tmp, @intCast(7000 + i), @intCast(i + 1), .disk, @intCast(i + 1), null));
    }
    try std.testing.expect(!tb.recordRetainingSlot(&extra, 0xDEAD_BEEF, 99, .ram, 1235, null));
    tb.record(&extra, 0xDEAD_BEEF, 88, .ram, 1234);
    try std.testing.expectError(error.StoreRequired, tb.releaseAll(null));
    for (tb.entries) |e| {
        try std.testing.expect(e.valid);
        try std.testing.expect(e.owns_backing);
        try std.testing.expect(e.summary_digest != 0xDEAD_BEEF);
    }

    // evictSemanticChunk with full owned tombstone table and store_opt == null keeps the node attached.
    {
        const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
        var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 1, 4, 64, 1, 16);
        defer pager.deinit();
        var tree = RadixMod.RadixTree.initWithLayers(allocator, &.{0});
        defer tree.deinit();
        defer _ = tree.clearAll(&pager);

        var tok: [16]u32 = undefined;
        for (&tok, 0..) |*t, i| t.* = @intCast(6100 + i);
        try pager.ensureRangeAllLayers(0, 0, 16);
        const nid = (try tree.insertFromSeq(&pager, 0, &tok, null)).?;
        try tree.markSemanticChunk(&.{nid}, 33);
        pager.freeSequence(0);
        // Simulate RAM-backed chunk node with offload_slot = 55.
        tree.nodes.items[nid].tier = .ram;
        tree.nodes.items[nid].offload_slot = 55;
        tree.offloaded_ram_blocks = 1;
        try std.testing.expectEqual(@as(usize, 0), tree.evictSemanticChunk(&pager, null, 33, &tb));
        try std.testing.expect(tree.nodes.items[nid].alive);
        try std.testing.expectEqual(@as(u32, 55), tree.nodes.items[nid].offload_slot);
        try std.testing.expectEqual(@as(usize, 1), tree.offloaded_ram_blocks);
        // Also refuses when both store_opt and tombstones_opt are null (cannot leak offload_slot).
        try std.testing.expectEqual(@as(usize, 0), tree.evictSemanticChunk(&pager, null, 33, null));
        try std.testing.expect(tree.nodes.items[nid].alive);
        try std.testing.expectEqual(@as(u32, 55), tree.nodes.items[nid].offload_slot);
        try std.testing.expectEqual(@as(usize, 1), tree.offloaded_ram_blocks);
    }

    // Overflow checks for CentroidIndexMeta.waveBufferCount and DirectZeroCopyEx wide mul.
    const sparse = @import("sparse_kv_ring.zig");
    const arch_spec = @import("../gpu/arch_spec.zig");
    const big_meta = sparse.CentroidIndexMeta{
        .centroid_dim = 64,
        .wave_buffer_slots = 64,
        .total_clusters = std.math.maxInt(u32),
    };
    try std.testing.expectEqual(@as(u32, 67_108_864), big_meta.waveBufferCount());
    const rdna3 = arch_spec.specFor(.gfx1100);
    try std.testing.expect(sparse.shouldUseDirectZeroCopyEx(rdna3, 16 * 1024 * 1024, true, .{
        .l3_reuse_num = @as(u64, 1) << 40,
        .l3_reuse_den = @as(u64, 1) << 42,
    }));
}
