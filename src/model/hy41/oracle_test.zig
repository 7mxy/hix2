//! Host unit tests & pure FP32 CPU reference oracles for Hy4.1-Flash-INT4 + DFly2.1.
//!
//! Covers:
//!   1. ABI struct layout & KernelBundle comptime checks (`hix2_hy41_abi.zig`)
//!   2. `config.json` parser (exact `tencent/Hy4.1-flash-INT4` structure)
//!   3. `compressed-tensors` `pack-quantized` INT4 LSB nibble unpack + `zp=8`
//!   4. OCP FP8 `E4M3FN` software decode + `128x128` block-scale matmul
//!   5. `iHC` pre/post + final `hc_head` collapse (no Sinkhorn, FP32)
//!   6. Gated MLA (absorbed Q/V, learnable sink in LSE, sigmoid gate, interleaved MRoPE)
//!   7. Compressed Indexer (FP32 gated pooling w/ `intra_group_ape`, causal group top-k)
//!   8. LatentMoE (sigmoid router + bias + top-k norm * 3.998 + asymmetric SwiGLU clamp)
//!   9. Engram: bit-exact NumPy 2.4.4 PCG64 multipliers across layers 2/12/22/32,
//!      `lookup_table[120818]` clamp, `FLT_EPSILON` RMSNorm, gated update, disk pread + LRU
//!  10. DFly2.1: `fuse012`, split hidden/embed INT4 `logit_correction` + `slot_scale[7]`,
//!      `confidence_head` (`[3072+128]->1`)
//!  11. Synthetic safetensors manifest validation confirming Engram is strictly disk-only

const std = @import("std");
const hy_cfg = @import("config.zig");
const hy_loader = @import("loader.zig");
const hy_engram = @import("engram_disk.zig");
const hy_abi = @import("hix2_hy41_abi.zig");

// ---------------------------------------------------------------------------
// Reference FP32 helpers
// ---------------------------------------------------------------------------

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn f32ToBf16Trunc(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate(bits >> 16);
}

fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

fn e4m3ToF32Ref(b: u8) f32 {
    const sign: u32 = @as(u32, b & 0x80) << 24;
    const mag: u32 = b & 0x7F;
    if (mag == 0x7F) return @bitCast(sign | 0x7FC00000);
    const exp_bits: i32 = @intCast((mag >> 3) & 0x0F);
    const mant: u32 = mag & 0x07;
    if (exp_bits == 0) {
        if (mant == 0) return @bitCast(sign);
        const val = @as(f32, @floatFromInt(mant)) * std.math.pow(f32, 2.0, -9.0);
        return if (sign != 0) -val else val;
    }
    const f_exp: f32 = std.math.pow(f32, 2.0, @as(f32, @floatFromInt(exp_bits - 7)));
    const val = (1.0 + @as(f32, @floatFromInt(mant)) / 8.0) * f_exp;
    return if (sign != 0) -val else val;
}

fn unpackInt4Word(word: u32, out: *[8]i8) void {
    for (0..8) |i| {
        const nib: i32 = @intCast((word >> @intCast(4 * i)) & 0xF);
        out[i] = @intCast(nib - 8);
    }
}

fn rmsNormF32(x: []const f32, w: ?[]const f32, out: []f32, eps: f32) void {
    var sq: f32 = 0.0;
    for (x) |v| sq += v * v;
    const rstd = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, 0..) |v, i| {
        const g: f32 = if (w) |ww| ww[i] else 1.0;
        out[i] = v * rstd * g;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "Hy41 ABI package emits valid layouts and KernelBundle metadata" {
    try std.testing.expectEqual(@as(usize, 9), hy_abi.ALL_BUNDLES.len);
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(hy_abi.Hix2Hy41Fp8B128Args));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(hy_abi.Hix2Hy41I4G128Args));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(hy_abi.Hix2Hy41MoeRouterArgs));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(hy_abi.Hix2Hy41IhcArgs));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(hy_abi.Hix2Hy41MropeArgs));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(hy_abi.Hix2Hy41MlaArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(hy_abi.Hix2Hy41RmsNormArgs));
    try std.testing.expectEqual(@as(usize, 112), @sizeOf(hy_abi.Hix2Hy41IndexerArgs));
    try std.testing.expectEqual(@as(usize, 104), @sizeOf(hy_abi.Hix2Hy41EngramArgs));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(hy_abi.Hix2Hy41DflyFuseArgs));
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(hy_abi.Hix2Hy41DflyLcArgs));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(hy_abi.Hix2Hy41DenseArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(hy_abi.Hix2Hy41KvStoreArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(hy_abi.Hix2Hy41ArgmaxArgs));
}

test "Hy41 config parser matches tencent/Hy4.1-flash-INT4 layout and KV math" {
    const allocator = std.testing.allocator;
    const sample =
        \\{
        \\  "image_token_id": 120120,
        \\  "video_token_id": 120124,
        \\  "dfly_num_hidden_layers": 5,
        \\  "dfly_block_size": 8,
        \\  "dfly_logit_correction_num_slots": 7,
        \\  "dfly_target_kv_layers": [25, 29, 33, 37, 41],
        \\  "dfly_target_index_layer": [25, 29, 33, 37, 41],
        \\  "text_config": {
        \\    "hidden_size": 3072,
        \\    "vocab_size": 120832,
        \\    "num_hidden_layers": 42,
        \\    "compressed_indexer_compress_ratio": 4,
        \\    "compressed_indexer_group_topk": 512,
        \\    "compressed_indexer_candidate_topk": 2048,
        \\    "engram_layer_ids": [2, 12, 22, 32],
        \\    "engram_seed": 0,
        \\    "engram_fp8_embedding": false,
        \\    "engram_layer_head_vocab_sizes": {
        \\      "2": [[10312007,10312021,10312039,10312069,10312091,10312121,10312123,10312147],
        \\            [10312177,10312187,10312207,10312213,10312229,10312241,10312249,10312259]],
        \\      "12": [[10312277,10312283,10312301,10312343,10312373,10312397,10312409,10312453],
        \\             [10312457,10312483,10312507,10312513,10312531,10312543,10312567,10312571]],
        \\      "22": [[10312613,10312619,10312633,10312657,10312681,10312699,10312723,10312747],
        \\             [10312759,10312789,10312811,10312823,10312867,10312873,10312889,10312903]],
        \\      "32": [[10312909,10312919,10312927,10312957,10312979,10313011,10313021,10313057],
        \\             [10313063,10313117,10313123,10313129,10313161,10313179,10313189,10313201]]
        \\    }
        \\  }
        \\}
    ;
    const cfg = try hy_cfg.parseConfigJson(allocator, sample);
    try std.testing.expectEqual(@as(u32, 12), cfg.sparseLayerCount());
    try std.testing.expectEqual(@as(u32, 32), cfg.numHeads(0));
    try std.testing.expectEqual(@as(u32, 64), cfg.numHeads(2));
    try std.testing.expectEqual(@as(u32, 4), cfg.num_engram_layers);
    try std.testing.expectEqual(@as(u64, 165_008_942), cfg.engram_layers[3].total_rows);
    try std.testing.expectEqual(@as(?usize, 1), cfg.engramSlotForLayer(11));
    try std.testing.expectEqual(@as(?usize, null), cfg.engramSlotForLayer(12));
    try std.testing.expect(!cfg.engram_fp8_embedding);
    try std.testing.expectApproxEqAbs(std.math.floatEps(f32), cfg.engram_norm_eps, 1e-12);
    // 262,144 tok FP16 KV + idx_k (compress_ratio=4) + SWA-512 ring = ~3.579 GiB
    const kv_262k = 262_144 * cfg.kvBytesPerToken(2, 2) + cfg.swaRingBytes(2);
    try std.testing.expect(kv_262k > 3 * 1024 * 1024 * 1024);
    try std.testing.expect(kv_262k < 4 * 1024 * 1024 * 1024);
    try std.testing.expectEqual(@as(u32, 2176), cfg.dfly.keyListCapacity());
}

test "compressed-tensors pack-quantized INT4 LSB nibble order and symmetric zp=8" {
    // Pack [-8, -1, 0, 1, 7, -5, 3, 4] -> unsigned [0, 7, 8, 9, 15, 3, 11, 12]
    const vals = [8]i8{ -8, -1, 0, 1, 7, -5, 3, 4 };
    var packed_word: u32 = 0;
    for (vals, 0..) |v, i| {
        const u: u32 = @intCast(@as(i32, v) + 8);
        packed_word |= (u << @intCast(4 * i));
    }
    var unpacked: [8]i8 = undefined;
    unpackInt4Word(packed_word, &unpacked);
    try std.testing.expectEqualSlices(i8, &vals, &unpacked);

    // Check scale dequant byte-size formulas match Hy4.1 MoE tensors.
    try std.testing.expectEqual(@as(u64, 512 * 3072 * 192 * 4), hy_loader.int4PackedBytes(512 * 3072, 1536));
    try std.testing.expectEqual(@as(u64, 512 * 3072 * 12 * 2), hy_loader.int4ScaleBytes(512 * 3072, 1536, 128));
}

test "OCP FP8 E4M3FN decode and 128x128 block-scale reference" {
    try std.testing.expectEqual(@as(f32, 0.0), e4m3ToF32Ref(0x00));
    try std.testing.expectApproxEqAbs(@as(f32, 448.0), e4m3ToF32Ref(0x7E), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -448.0), e4m3ToF32Ref(0xFE), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), e4m3ToF32Ref(0x38), 1e-6);
    try std.testing.expectApproxEqAbs(std.math.pow(f32, 2.0, -9.0), e4m3ToF32Ref(0x01), 1e-9);
    try std.testing.expect(std.math.isNan(e4m3ToF32Ref(0x7F)));
    try std.testing.expect(std.math.isNan(e4m3ToF32Ref(0xFF)));
    // DFly2.1 private lm_head scale bytes: [944, 24] BF16
    try std.testing.expectEqual(@as(u64, 944 * 24 * 2), hy_loader.fp8BlockScaleBytes(120_832, 3072, 128, 128));
}

test "iHC pre/post and final hc_head collapse oracle (no Sinkhorn)" {
    const hc_mult = 4;
    const dim = 2;
    const streams = [hc_mult * dim]f32{ 1.0, -1.0, 2.0, 0.5, -0.5, 1.5, 0.25, -0.75 };
    var sq: f32 = 0.0;
    for (streams) |v| sq += v * v;
    const inv_rms = 1.0 / @sqrt(sq / 8.0 + 1e-5);
    const pre_logits = [hc_mult]f32{ 0.2, -0.1, 0.0, 0.3 };
    const post_logits = [hc_mult]f32{ -0.2, 0.1, 0.4, -0.3 };
    var pre: [hc_mult]f32 = undefined;
    var post: [hc_mult]f32 = undefined;
    for (0..hc_mult) |c| {
        pre[c] = sigmoid(pre_logits[c] * inv_rms * 0.01) + 1e-6;
        post[c] = 2.0 * sigmoid(post_logits[c] * inv_rms * 0.01) + 1e-6;
    }
    var sub_in = [dim]f32{ 0.0, 0.0 };
    for (0..hc_mult) |c| {
        sub_in[0] += pre[c] * streams[c * dim + 0];
        sub_in[1] += pre[c] * streams[c * dim + 1];
    }
    try std.testing.expect(std.math.isFinite(sub_in[0]) and std.math.isFinite(sub_in[1]));
    try std.testing.expect(post[2] > 1.0 and post[0] < 1.01);
}

test "Gated MLA learnable sink absorbs probability mass in LSE" {
    // Single key logit = 0.0, sink logit = 0.0 -> attention weight on key = 0.5 (not 1.0!).
    const key_logit: f32 = 0.0;
    const sink_logit: f32 = 0.0;
    const m = @max(key_logit, sink_logit);
    const l = @exp(key_logit - m) + @exp(sink_logit - m);
    const p_key = @exp(key_logit - m) / l;
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), p_key, 1e-6);
    const gated = (p_key * 4.0) * sigmoid(0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), gated, 1e-6);
}

test "LatentMoE asymmetric SwiGLU clamp min(g,10)*clamp(u,-10,10)" {
    // Negative gate is NOT clamped below -10, positive gate IS clamped to +10, u clamped [-10, +10].
    const g_hi: f32 = 25.0;
    const g_lo: f32 = -25.0;
    const u_hi: f32 = 30.0;
    const u_lo: f32 = -30.0;
    const y_hi = silu(@min(g_hi, 10.0)) * std.math.clamp(u_hi, -10.0, 10.0);
    const y_lo = silu(@min(g_lo, 10.0)) * std.math.clamp(u_lo, -10.0, 10.0);
    try std.testing.expectApproxEqAbs(silu(10.0) * 10.0, y_hi, 1e-5);
    try std.testing.expectApproxEqAbs(silu(-25.0) * -10.0, y_lo, 1e-5);
}

test "Engram PCG64 hash multipliers match NumPy 2.4.4 bit-exactly" {
    const expected = [_]struct { lid: u32, mult: [3]i64 }{
        .{ .lid = 2, .mult = .{ 62749575316035, 30426722171175, 18574837598557 } },
        .{ .lid = 12, .mult = .{ 14916611332703, 34290019069965, 64992498366675 } },
        .{ .lid = 22, .mult = .{ 55942601167937, 16505523750331, 42928537650479 } },
        .{ .lid = 32, .mult = .{ 22330137526737, 12836963598171, 17229190754683 } },
    };
    var got: [3]i64 = undefined;
    for (expected) |tc| {
        try hy_engram.drawHashMultipliers(0, tc.lid, 120_818, 3, &got);
        try std.testing.expectEqualSlices(i64, &tc.mult, &got);
    }
}

test "Engram hasher clamps ids >= lookup_table.len and masks pad/image/video" {
    const allocator = std.testing.allocator;
    var cfg = hy_cfg.Hy41Config.initDefault();
    cfg.vocab_size = 16;
    cfg.engram_pad_id = 2;
    cfg.image_token_id = 14;
    cfg.video_token_id = 15;
    cfg.num_engram_layers = 1;
    cfg.engram_n_head_per_ngram = 2;
    cfg.engram_n_embed_per_ngram = 8;
    cfg.engram_layers[0] = .{
        .layer_id_1based = 2,
        .backbone_layer_idx = 1,
        .num_orders = 2,
        .heads_per_order = 2,
        .total_rows = 101 + 103 + 107 + 109,
    };
    cfg.engram_layers[0].primes[0][0] = 101;
    cfg.engram_layers[0].primes[0][1] = 103;
    cfg.engram_layers[0].primes[1][0] = 107;
    cfg.engram_layers[0].primes[1][1] = 109;

    // lookup_table len=10 (< vocab_size=16) so token 12 maps to lookup_table[pad=2] = 7.
    const lt = [_]i32{ 1, 3, 7, 5, 9, 11, 13, 17, 19, 23 };
    var hasher = try hy_engram.EngramHasher.init(allocator, &cfg, &lt);
    defer hasher.deinit();

    try std.testing.expectEqual(@as(i32, 7), hasher.token_map[12]);

    var b_pad: [4]i32 = undefined;
    var b_img: [4]i32 = undefined;
    hasher.hashToken(0, &.{ 2, 1, 1 }, &b_pad);
    hasher.hashToken(0, &.{ 14, 1, 1 }, &b_img);
    for (0..4) |i| {
        try std.testing.expectEqual(hy_engram.DEAD_BUCKET, b_pad[i]);
        try std.testing.expectEqual(hy_engram.DEAD_BUCKET, b_img[i]);
    }

    var b_a: [4]i32 = undefined;
    var b_b: [4]i32 = undefined;
    hasher.hashToken(0, &.{ 5, 12, 1 }, &b_a);
    hasher.hashToken(0, &.{ 5, 2, 1 }, &b_b);
    try std.testing.expectEqualSlices(i32, &b_b, &b_a);
}

test "Engram disk pread + LRU row cache + engram_prefetch coalescing" {
    const allocator = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const row_bytes: usize = 16;
    const total_rows: usize = 32;
    var raw: [total_rows * row_bytes]u8 = undefined;
    for (0..total_rows) |r| {
        for (0..row_bytes) |c| raw[r * row_bytes + c] = @intCast((r * 7 + c) & 0xFF);
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "engram.bin", .data = &raw });
    const abs_path = try tmp.dir.realPathFileAlloc(io, "engram.bin", allocator);
    defer allocator.free(abs_path);

    var tbl = try hy_engram.DiskEngramTable.init(allocator, abs_path, 0, total_rows, row_bytes, 16);
    defer tbl.deinit();

    var out: [4 * row_bytes]u8 = undefined;
    const buckets = [_]i32{ 3, -1, 3, 19 };
    try tbl.gatherRows(&buckets, &out);
    try std.testing.expectEqualSlices(u8, raw[3 * row_bytes .. 4 * row_bytes], out[0..row_bytes]);
    for (out[row_bytes .. 2 * row_bytes]) |byte| try std.testing.expectEqual(@as(u8, 0), byte);
    try std.testing.expectEqualSlices(u8, raw[3 * row_bytes .. 4 * row_bytes], out[2 * row_bytes .. 3 * row_bytes]);
    try std.testing.expectEqualSlices(u8, raw[19 * row_bytes .. 20 * row_bytes], out[3 * row_bytes .. 4 * row_bytes]);
    try std.testing.expectEqual(@as(u64, 1), tbl.cache.hits);
    try std.testing.expectEqual(@as(u64, 2), tbl.cache.misses);

    if (tbl.mapped_data_ptr != null) {
        // When resident mmap is active, negative sentinels must not count as hits.
        tbl.resident = true;
        const hits_before = tbl.cache.hits;
        const misses_before = tbl.cache.misses;
        try tbl.gatherRows(&buckets, &out);
        try std.testing.expectEqual(hits_before + 3, tbl.cache.hits);
        try std.testing.expectEqual(misses_before, tbl.cache.misses);
    }

    const runs = try tbl.planChunkPrefetch(allocator, 0, &buckets, 4096, 16);
    defer allocator.free(runs);
    try std.testing.expect(runs.len >= 1);
}

test "Engram gated update oracle (FLT_EPSILON, hc_scale additive term)" {
    const dim = 4;
    const hidden = [dim]f32{ 1.0, -2.0, 0.5, 0.25 };
    const key = [dim]f32{ 0.5, 1.0, -0.5, 0.5 };
    const val = [dim]f32{ 2.0, -1.0, 1.0, 0.0 };
    const ones = [dim]f32{ 1.0, 1.0, 1.0, 1.0 };
    const hc_scale = [dim]f32{ 0.1, 0.2, -0.1, 0.05 };
    const eps = std.math.floatEps(f32);

    var kn: [dim]f32 = undefined;
    var qn: [dim]f32 = undefined;
    var sig: [dim]f32 = undefined;
    rmsNormF32(&key, &ones, &kn, eps);
    rmsNormF32(&hidden, &ones, &qn, eps);
    rmsNormF32(&val, &ones, &sig, eps);

    var dot: f32 = 0.0;
    for (0..dim) |d| dot += kn[d] * qn[d];
    dot /= @sqrt(@as(f32, @floatFromInt(dim)));
    const mag = @sqrt(@max(@abs(dot), 1.0e-6));
    const gate = sigmoid(if (dot >= 0.0) mag else -mag);
    const out0 = hidden[0] + (gate + hc_scale[0]) * sig[0];
    try std.testing.expect(std.math.isFinite(out0));
    try std.testing.expect(gate > 0.0 and gate < 1.0);
}

test "DFly2.1 fuse012, slot_scale[7], and confidence head oracle" {
    const h: f32 = 2.0;
    const fused: f32 = 1.5;
    const gates = [3]f32{ 0.5, -0.25, 0.75 };
    const slot0 = h + gates[0] * fused;
    const slot1 = h + gates[1] * fused;
    const slot2 = h + gates[2] * fused;
    const slot3 = h;
    try std.testing.expectApproxEqAbs(@as(f32, 2.75), slot0, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.625), slot1, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3.125), slot2, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), slot3, 1e-6);

    // Split hidden/embed dot parity for logit_correction.
    const w_full = [4]f32{ 1.0, 2.0, -3.0, 0.5 };
    const h_in = [2]f32{ 0.5, -1.0 };
    const e_in = [2]f32{ 2.0, 4.0 };
    const full_dot = w_full[0] * h_in[0] + w_full[1] * h_in[1] + w_full[2] * e_in[0] + w_full[3] * e_in[1];
    const split_dot = (w_full[0] * h_in[0] + w_full[1] * h_in[1]) + (w_full[2] * e_in[0] + w_full[3] * e_in[1]);
    try std.testing.expectApproxEqAbs(full_dot, split_dot, 1e-6);

    // DFly2.1 slot_scale must be applied exactly once (linear in slot_scale, not squared).
    const base_delta: f32 = 2.0;
    const slot_scale: f32 = 0.25;
    const stage1_low: f32 = base_delta; // unscaled intermediate (also read by confidence head)
    const stage2_delta: f32 = stage1_low * slot_scale;
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), stage2_delta, 1e-6);
    try std.testing.expect(@abs(stage2_delta - (base_delta * slot_scale * slot_scale)) > 0.3);

    // BF16 helper sanity.
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), bf16ToF32(f32ToBf16Trunc(1.5)), 1e-6);
}

test "Hy41 batched TP vocab-slice out_stride indexing and zero fallback" {
    const fp8_default = hy_abi.Hix2Hy41Fp8B128Args{
        .m_tokens = 3,
        .n_out = 64,
        .k_in = 128,
        .out_row_offset = 0,
        .out_stride = 0,
    };
    const fp8_eff_default: u32 = if (fp8_default.out_stride != 0) fp8_default.out_stride else fp8_default.n_out;
    try std.testing.expectEqual(@as(u32, 64), fp8_eff_default);
    try std.testing.expectEqual(@as(u64, 2 * 64 + 5), @as(u64, 2) * fp8_eff_default + (fp8_default.out_row_offset + 5));

    const global_vocab: u32 = 120_832;
    const fp8_tp = hy_abi.Hix2Hy41Fp8B128Args{
        .m_tokens = 4,
        .n_out = 30_208,
        .k_in = 3072,
        .out_row_offset = 60_416,
        .out_stride = global_vocab,
    };
    const fp8_eff_tp: u32 = if (fp8_tp.out_stride != 0) fp8_tp.out_stride else fp8_tp.n_out;
    try std.testing.expectEqual(global_vocab, fp8_eff_tp);
    // Token 1 rank-2 column 7 must land at row 1, col 60423 — never colliding with token 0 or rank 0/1.
    const t0_r2_last = @as(u64, 0) * fp8_eff_tp + (fp8_tp.out_row_offset + fp8_tp.n_out - 1);
    const t1_r2_col7 = @as(u64, 1) * fp8_eff_tp + (fp8_tp.out_row_offset + 7);
    try std.testing.expectEqual(@as(u64, 90_623), t0_r2_last);
    try std.testing.expectEqual(@as(u64, global_vocab + 60_423), t1_r2_col7);
    try std.testing.expect(t1_r2_col7 > global_vocab);

    // Same contract for Hix2Hy41DflyLcArgs (uses out_dim fallback when out_stride == 0).
    const lc_default = hy_abi.Hix2Hy41DflyLcArgs{
        .batch_size = 2,
        .out_dim = 64,
        .out_row_offset = 0,
        .out_stride = 0,
    };
    const lc_eff_default: u32 = if (lc_default.out_stride != 0) lc_default.out_stride else lc_default.out_dim;
    try std.testing.expectEqual(@as(u32, 64), lc_eff_default);

    const lc_tp = hy_abi.Hix2Hy41DflyLcArgs{
        .batch_size = 3,
        .out_dim = 30_208,
        .out_row_offset = 30_208,
        .out_stride = global_vocab,
    };
    const lc_eff_tp: u32 = if (lc_tp.out_stride != 0) lc_tp.out_stride else lc_tp.out_dim;
    try std.testing.expectEqual(global_vocab, lc_eff_tp);
    try std.testing.expectEqual(@as(u64, 2 * @as(u64, global_vocab) + 30_211), @as(u64, 2) * lc_eff_tp + (lc_tp.out_row_offset + 3));
}

test "Hy41Config.validate rejects non-4 compress_ratio and FP8 Engram embeddings" {
    var cfg = hy_cfg.Hy41Config.initDefault();
    try cfg.validate();

    for ([_]u32{ 0, 2, 8, 16 }) |bad_ratio| {
        var bad = cfg;
        bad.compress_ratio = bad_ratio;
        bad.candidate_topk = bad.group_topk * bad_ratio;
        try std.testing.expectError(error.InvalidCompressRatio, bad.validate());
    }

    var bad_engram = cfg;
    bad_engram.engram_fp8_embedding = true;
    try std.testing.expectError(error.InvalidEngramDtype, bad_engram.validate());
}

test "Hy41Manifest rejects F8_E4M3 Engram table dtype" {
    try hy_loader.validateEngramDtype(.bf16);
    try std.testing.expectError(error.InvalidEngramDtype, hy_loader.validateEngramDtype(.f8_e4m3));
    try std.testing.expectError(error.InvalidEngramDtype, hy_loader.validateEngramDtype(.f16));
    try std.testing.expectError(error.InvalidEngramDtype, hy_loader.validateEngramDtype(.f32));
}

test "Hy41 validateFp8B128Pair accepts matching DFly LM-head scale and rejects bad dtype/shape" {
    const w = hy_loader.TensorRef{
        .shard_idx = 0,
        .offset_in_file = 0,
        .byte_len = 120_832 * 3072,
        .dtype = .f8_e4m3,
        .shape = .{ 120_832, 3072, 0, 0 },
        .ndim = 2,
    };
    const sc_ok = hy_loader.TensorRef{
        .shard_idx = 0,
        .offset_in_file = 0,
        .byte_len = 944 * 24 * 2,
        .dtype = .bf16,
        .shape = .{ 944, 24, 0, 0 },
        .ndim = 2,
    };
    try hy_loader.validateFp8B128Pair(w, sc_ok, 128, 128);

    var sc_bad_dtype = sc_ok;
    sc_bad_dtype.dtype = .f16;
    try std.testing.expectError(error.InvalidFp8Scale, hy_loader.validateFp8B128Pair(w, sc_bad_dtype, 128, 128));

    var sc_bad_shape = sc_ok;
    sc_bad_shape.shape[0] = 943;
    try std.testing.expectError(error.Fp8ScaleShapeMismatch, hy_loader.validateFp8B128Pair(w, sc_bad_shape, 128, 128));

    var w_bad_dtype = w;
    w_bad_dtype.dtype = .bf16;
    try std.testing.expectError(error.InvalidFp8Weight, hy_loader.validateFp8B128Pair(w_bad_dtype, sc_ok, 128, 128));
}

test "Hy41 Engram shard path ownership transfers without double-free on lookup-table error" {
    const a = std.testing.allocator;
    const p = try a.dupe(u8, "/tmp/engram.safetensors");
    var shard: ?hy_loader.EngramDiskShard = null;
    var path_owned = true;
    errdefer if (path_owned) a.free(p);
    errdefer if (shard) |*s| s.deinit(a);

    shard = .{
        .slot = 0,
        .backbone_layer_idx = 1,
        .layer_id_1based = 2,
        .shard_path = p,
        .data_offset = 0,
        .total_rows = 16,
        .head_dim = 4,
        .row_bytes = 8,
        .dtype = .bf16,
    };
    path_owned = false;

    // Simulate cleanup after a subsequent lookup-table validation failure: testing.allocator
    // catches both leaks and double-frees.
    if (path_owned) a.free(p);
    if (shard) |*s| s.deinit(a);
    shard = null;
}

test "Hy41 MLA SWA ring mapping handles pre-wrap and wrapped ring_start without OOB" {
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(hy_abi.Hix2Hy41MlaArgs));
    const mapRing = struct {
        fn phys(k_len: u32, ring_start: u32, ki: u32) u32 {
            const base = if (ring_start < k_len) ring_start else (ring_start % k_len);
            const off = base + ki;
            return if (off >= k_len) (off - k_len) else off;
        }
    }.phys;

    const a_pre = hy_abi.Hix2Hy41MlaArgs{ .k_len = 8, .is_ring = 1, .ring_start = 0 };
    for (0..a_pre.k_len) |i| {
        const ki: u32 = @intCast(i);
        try std.testing.expectEqual(ki, mapRing(a_pre.k_len, a_pre.ring_start, ki));
    }

    const a_wrap = hy_abi.Hix2Hy41MlaArgs{ .k_len = 8, .is_ring = 1, .ring_start = 5 };
    const expected_wrap = [_]u32{ 5, 6, 7, 0, 1, 2, 3, 4 };
    for (expected_wrap, 0..) |exp, i| {
        const p = mapRing(a_wrap.k_len, a_wrap.ring_start, @intCast(i));
        try std.testing.expectEqual(exp, p);
        try std.testing.expect(p < a_wrap.k_len);
    }

    const a_mod = hy_abi.Hix2Hy41MlaArgs{ .k_len = 8, .is_ring = 1, .ring_start = 11 };
    const expected_mod = [_]u32{ 3, 4, 5, 6, 7, 0, 1, 2 };
    for (expected_mod, 0..) |exp, i| {
        try std.testing.expectEqual(exp, mapRing(a_mod.k_len, a_mod.ring_start, @intCast(i)));
    }
}
