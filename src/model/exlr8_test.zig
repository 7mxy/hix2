// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Host unit tests for `src/loader/exlr8.zig` (`exlr8-v4` / `exlr8-v2` / `v5`-ready).
//! Validates normative FORMAT.md whole-table SHA-256 prefixes, synthetic tile hashes,
//! E4M3 rounding, q7x exactness, __pad.* skipping, base-first qheal/overrides checksum
//! enforcement, per_expert + 2-matrix LatentMoE, TP ownership partition, and dense int8 gG.

const std = @import("std");
const exlr8 = @import("../loader/exlr8.zig");
const st = @import("../loader/safetensors.zig");
const mxfp = @import("../quant/mxfp.zig");

fn sha256HexPrefix8(data: []const u8, out_hex: *[16]u8) []const u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
    const lut = "0123456789abcdef";
    for (0..8) |i| {
        out_hex[2 * i] = lut[digest[i] >> 4];
        out_hex[2 * i + 1] = lut[digest[i] & 0xF];
    }
    return out_hex[0..16];
}

test "exlr8 codebook whole-table SHA-256 prefixes match FORMAT.md" {
    const a = std.testing.allocator;
    var hex: [16]u8 = undefined;

    // 16-bit codebooks: mcg & mul1 (65,536 states)
    const n16: usize = 1 << 16;
    const buf_f16 = try a.alloc(u16, n16);
    defer a.free(buf_f16);
    const buf_e4m3 = try a.alloc(u8, n16);
    defer a.free(buf_e4m3);
    const buf_i16 = try a.alloc(i16, n16);
    defer a.free(buf_i16);

    for (0..n16) |s| {
        const v = exlr8.decodeMcgStateF16(@intCast(s), true);
        buf_f16[s] = @bitCast(v);
        buf_e4m3[s] = exlr8.roundF16ToE4m3Byte(v);
    }
    try std.testing.expectEqualStrings("95383563929baa9d", sha256HexPrefix8(std.mem.sliceAsBytes(buf_f16), &hex));
    try std.testing.expectEqualStrings("852259a151b9d7c4", sha256HexPrefix8(buf_e4m3, &hex));

    for (0..n16) |s| {
        const raw = exlr8.decodeMul1StateRawF16(@intCast(s));
        buf_f16[s] = @bitCast(raw);
        buf_e4m3[s] = exlr8.roundF16ToE4m3Byte(raw);
        buf_i16[s] = exlr8.decodeMul1StateI16(@intCast(s));
    }
    try std.testing.expectEqualStrings("bc48d02cb1c14939", sha256HexPrefix8(std.mem.sliceAsBytes(buf_f16), &hex));
    try std.testing.expectEqualStrings("ee3283e85586daec", sha256HexPrefix8(buf_e4m3, &hex));
    try std.testing.expectEqualStrings("85abd370a7531193", sha256HexPrefix8(std.mem.sliceAsBytes(buf_i16), &hex));

    // 20-bit codebooks: pmcgx, pmul1x, q7x (1,048,576 states)
    const n20: usize = 1 << 20;
    const p_f16 = try a.alloc(u16, n20 * 2);
    defer a.free(p_f16);
    const p_e4m3 = try a.alloc(u8, n20 * 2);
    defer a.free(p_e4m3);
    const p_i16 = try a.alloc(i16, n20 * 2);
    defer a.free(p_i16);
    const q_i8 = try a.alloc(i8, n20 * 4);
    defer a.free(q_i8);

    for (0..n20) |w| {
        const v = exlr8.decodePmcgxStateF16(@intCast(w), true);
        p_f16[2 * w] = @bitCast(v[0]);
        p_f16[2 * w + 1] = @bitCast(v[1]);
        p_e4m3[2 * w] = exlr8.roundF16ToE4m3Byte(v[0]);
        p_e4m3[2 * w + 1] = exlr8.roundF16ToE4m3Byte(v[1]);
    }
    try std.testing.expectEqualStrings("c2f33d5515f86e4c", sha256HexPrefix8(std.mem.sliceAsBytes(p_f16), &hex));
    try std.testing.expectEqualStrings("7f66c49ed68c726c", sha256HexPrefix8(p_e4m3, &hex));

    for (0..n20) |w| {
        const v = exlr8.decodePmul1xStateRawF16(@intCast(w));
        p_f16[2 * w] = @bitCast(v[0]);
        p_f16[2 * w + 1] = @bitCast(v[1]);
        p_e4m3[2 * w] = exlr8.roundF16ToE4m3Byte(v[0]);
        p_e4m3[2 * w + 1] = exlr8.roundF16ToE4m3Byte(v[1]);
        const iv = exlr8.decodePmul1xStateI16(@intCast(w));
        p_i16[2 * w] = iv[0];
        p_i16[2 * w + 1] = iv[1];
    }
    try std.testing.expectEqualStrings("c7f10379ba9c1105", sha256HexPrefix8(std.mem.sliceAsBytes(p_f16), &hex));
    try std.testing.expectEqualStrings("b6973dd205d4bc1b", sha256HexPrefix8(p_e4m3, &hex));
    try std.testing.expectEqualStrings("1371509153e88d27", sha256HexPrefix8(std.mem.sliceAsBytes(p_i16), &hex));

    for (0..n20) |w| {
        const q = exlr8.decodeQ7xStateI8(@intCast(w));
        inline for (0..4) |m| {
            try std.testing.expect(q[m] >= -3 and q[m] <= 3);
            q_i8[4 * w + m] = q[m];
        }
    }
    try std.testing.expectEqualStrings("816e8f1d64a39125", sha256HexPrefix8(std.mem.sliceAsBytes(q_i8), &hex));
}

test "exlr8 synthetic tile decode hashes and E4M3 subnormal exactness" {
    var raw: [256]u8 = undefined;
    for (&raw, 0..) |*b, j| b.* = @intCast((37 * j + 11) & 0xFF);

    const cases = [_]struct { spec: exlr8.CodebookSpec, k_x4: u32, want: []const u8 }{
        .{ .spec = .{ .kind = .mcg, .f16_mode = false }, .k_x4 = 12, .want = "640c2065964c409d" },
        .{ .spec = .{ .kind = .mul1, .f16_mode = false }, .k_x4 = 12, .want = "eaa28e21af3b58e2" },
        .{ .spec = .{ .kind = .pmcgx, .f16_mode = false }, .k_x4 = 8, .want = "d5b6cc4ed594469f" },
        .{ .spec = .{ .kind = .pmul1x, .f16_mode = false }, .k_x4 = 6, .want = "37f9be48867ea152" },
        .{ .spec = .{ .kind = .pmul1x, .f16_mode = true }, .k_x4 = 24, .want = "aebf5b38d2a71e33" },
        .{ .spec = .{ .kind = .q7x, .f16_mode = false }, .k_x4 = 3, .want = "60be2fb85e3b169f" },
        .{ .spec = .{ .kind = .q7x, .f16_mode = false }, .k_x4 = 4, .want = "8fd430c22ac032ec" },
        .{ .spec = .{ .kind = .q7x, .f16_mode = false }, .k_x4 = 5, .want = "925d3df60388d162" },
    };

    var out: [256]f32 = undefined;
    var hex: [16]u8 = undefined;
    for (cases) |c| {
        const len = exlr8.tileByteLen(c.k_x4);
        try exlr8.decodeTileF32(c.spec, c.k_x4, raw[0..len], &out);
        try std.testing.expectEqualStrings(c.want, sha256HexPrefix8(std.mem.sliceAsBytes(&out), &hex));
    }

    // E4M3FN subnormals (2^-9 .. 7*2^-9) and saturation (+-448.0).
    for (1..8) |m| {
        const expected: f32 = @as(f32, @floatFromInt(m)) / 512.0;
        const b = mxfp.f32ToFp8E4m3(expected);
        try std.testing.expectEqual(@as(u8, @intCast(m)), b);
        try std.testing.expectEqual(expected, mxfp.fp8E4m3ToF32(b));
    }
    try std.testing.expectEqual(@as(f16, 448.0), exlr8.roundF16ViaE4m3(@as(f16, 1000.0)));
    try std.testing.expectEqual(@as(f16, -448.0), exlr8.roundF16ViaE4m3(@as(f16, -1000.0)));

    // H128 Sylvester FWHT is self-inverse (involution).
    var v: [128]f32 = undefined;
    var orig: [128]f32 = undefined;
    for (0..128) |i| {
        v[i] = @sin(@as(f32, @floatFromInt(i)) * 0.23);
        orig[i] = v[i];
    }
    exlr8.h128InplaceF32(&v);
    exlr8.h128InplaceF32(&v);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(orig[i], v[i], 1e-5);
    }

    // q7x-f16 must be rejected.
    try std.testing.expectError(error.UnsupportedCodebook, exlr8.parseCodebookSuffix("q7x-f16"));
}

test "exlr8 manifest parsing handles v2, v4, per_expert, LatentMoE, overrides, dense options, and __pad skipping" {
    const a = std.testing.allocator;

    // 1) exlr8-v2-manifest without `requires` (DeepSeek-V4.1-Flash style).
    const v2_json =
        \\{"format":"exlr8-v2-manifest","version":4,"layers":{"0":{"store":"k3","codebook":"pmcgx"},"10":{"store":"k3","codebook":"mul1"},"40":{"store":"mxfp4"}}}
    ;
    var m2 = try exlr8.parseManifestJson(a, v2_json);
    defer m2.deinit();
    try std.testing.expectEqual(exlr8.ManifestFormat.exlr8_v2_manifest, m2.format);
    try std.testing.expect(!m2.has_requires);
    try std.testing.expectEqual(@as(usize, 3), m2.layers.len);

    // 2) exlr8-v4-manifest with per_expert mixing, PR #22 `overrides`, 2-matrix LatentMoE, variable shared_u, dense options.
    const v4_json =
        \\{"format":"exlr8-v4-manifest","version":1,"requires":{"mixing":"per_expert","trellis":["pmul1x-f16","mul1-f16"],"stores":["k1p5","k2"]},"overrides":{"note":"ov225"},"dense":{"options":["base","tuned"],"0":{"q_proj":"k6"}},"shared_U":48,"moe_intermediate_sizes":[2048,3072],"layers":{"0":{"store":"k1p5","codebook":"pmul1x-f16","matrices":["up","down"]},"1":{"store":"k2","codebook":"mul1-f16","shared_u":64,"matrices":["gate","up","down"]}}}
    ;
    var m4 = try exlr8.parseManifestJson(a, v4_json);
    defer m4.deinit();
    try std.testing.expectEqual(exlr8.ManifestFormat.exlr8_v4_manifest, m4.format);
    try std.testing.expectEqual(exlr8.MixingMode.per_expert, m4.mixing);
    try std.testing.expectEqual(exlr8.OverlayTerm.overrides, m4.overlay_term);
    try std.testing.expectEqual(@as(usize, 2), m4.dense_options.len);
    const order = try m4.denseSearchOrder(a);
    defer {
        for (order) |p| a.free(p);
        a.free(order);
    }
    try std.testing.expectEqualStrings("dense", order[0]);
    try std.testing.expectEqualStrings("dense/base", order[1]);
    try std.testing.expectEqualStrings("dense/tuned", order[2]);
    try std.testing.expectEqualStrings("k6", m4.dense_selections.get("0/q_proj").?);

    var saw_l0 = false;
    var saw_l1 = false;
    for (m4.layers) |lp| {
        if (lp.layer_idx == 0) {
            saw_l0 = true;
            try std.testing.expectEqual(exlr8.ExpertTopology.latent_moe_2mat, lp.topology);
            try std.testing.expectEqual(@as(?u32, 2048), lp.moe_intermediate_size);
            try std.testing.expectEqual(@as(?u32, 48), lp.shared_u);
        } else if (lp.layer_idx == 1) {
            saw_l1 = true;
            try std.testing.expectEqual(exlr8.ExpertTopology.swiglu_3mat, lp.topology);
            try std.testing.expectEqual(@as(?u32, 3072), lp.moe_intermediate_size);
            try std.testing.expectEqual(@as(?u32, 64), lp.shared_u);
        }
    }
    try std.testing.expect(saw_l0 and saw_l1);

    // 3) Future exlr8-v5-manifest fails cleanly with UnsupportedManifestFormat.
    try std.testing.expectError(
        error.UnsupportedManifestFormat,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v5-manifest\",\"version\":1}"),
    );

    // 4) Invalid dense option rejected.
    try std.testing.expectError(
        error.InvalidDenseOption,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"dense\":[\"../evil\"]}"),
    );

    // 5) Packed manifest safetensors containing __pad.0, __pad.1, bundled slice, and eligible qheal overlay.
    const hdr =
        \\{"__metadata__":{"manifest":"{\"format\":\"exlr8-v4-manifest\",\"version\":1,\"qheal\":{},\"requires\":{\"mixing\":\"width\",\"trellis\":[\"mul1\"],\"stores\":[\"k3\"]}}"},"__pad.0":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"__pad.1":{"dtype":"U8","shape":[4],"data_offsets":[4,8]},"experts.L000.Pk3.gate.su_block":{"dtype":"F16","shape":[2],"data_offsets":[8,12]},"slices.tp4.k3.rank2.Pk3.index":{"dtype":"U64","shape":[1],"data_offsets":[12,20]}}
    ;
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(a);
    var len_b: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_b, hdr.len, .little);
    try buf.appendSlice(a, &len_b);
    try buf.appendSlice(a, hdr);
    const payload = [_]u8{
        0, 0, 0, 0, 0, 0, 0, 0, // __pad.0, __pad.1
        0x00, 0x3C, 0x00, 0x40, // F16 [1.0, 2.0]
        1, 0, 0, 0, 0, 0, 0, 0, // U64 [1]
    };
    try buf.appendSlice(a, &payload);

    var sf = try st.SafetensorsFile.fromSlice(a, buf.items);
    defer sf.deinit();
    const emb = try exlr8.extractEmbeddedManifestJson(a, buf.items);
    defer if (emb) |e| a.free(e);
    try std.testing.expect(emb != null);

    var pm = try exlr8.parseManifestSafetensors(a, &sf, emb);
    defer pm.deinit();
    try std.testing.expectEqual(@as(usize, 2), pm.skipped_pad_tensors);
    try std.testing.expectEqual(@as(usize, 1), pm.overlay_tensor_names.len);
    try std.testing.expectEqual(@as(usize, 1), pm.bundled_slice_names.len);
    try std.testing.expectEqual(exlr8.OverlayTerm.qheal, pm.overlay_term);

    const bsk = exlr8.parseBundledSliceKey(pm.bundled_slice_names[0]).?;
    try std.testing.expectEqual(@as(usize, 4), bsk.tp_world);
    try std.testing.expectEqualStrings("k3", bsk.store);
    try std.testing.expectEqual(@as(usize, 2), bsk.rank);
    try std.testing.expectEqualStrings("Pk3.index", bsk.tensor_name);

    // 6) Auto-detect & ambiguity rules (zero new env vars).
    try std.testing.expectEqualStrings(
        "exlr8-manifest-k3.json",
        try exlr8.selectManifestFile(&.{"exlr8-manifest-k3.json"}, null),
    );
    // String-form layer shorthand infers k_x4 just like object form.
    var m_str = try exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"layers\":{\"0\":\"k3\",\"1\":\"mxfp4\"}}");
    defer m_str.deinit();
    var saw_str_k3 = false;
    var saw_str_mxfp4 = false;
    for (m_str.layers) |lp| {
        if (lp.layer_idx == 0) {
            saw_str_k3 = true;
            try std.testing.expectEqual(@as(?u32, 12), lp.k_x4);
        } else if (lp.layer_idx == 1) {
            saw_str_mxfp4 = true;
            try std.testing.expectEqual(@as(?u32, null), lp.k_x4);
        }
    }
    try std.testing.expect(saw_str_k3 and saw_str_mxfp4);
    try std.testing.expectError(
        error.MultipleManifestsRequireFlag,
        exlr8.selectManifestFile(&.{ "exlr8-manifest-bit322.json", "exlr8-manifest-qh322.safetensors" }, null),
    );
    try std.testing.expectEqualStrings(
        "exlr8-manifest-qh322.safetensors",
        try exlr8.selectManifestFile(&.{ "exlr8-manifest-bit322.json", "exlr8-manifest-qh322.safetensors" }, "qh322"),
    );
    try std.testing.expectError(
        error.AmbiguousManifestPair,
        exlr8.selectManifestFile(&.{ "exlr8-manifest-qh322.json", "exlr8-manifest-qh322.safetensors" }, "qh322"),
    );
}

test "exlr8 qheal base-first checksum ordering, refusal cases, TP partition, and dense int8 gG" {
    const a = std.testing.allocator;

    const trellis_data = [_]u8{ 0x11, 0x22, 0x33, 0x44 };
    const chan_data = [_]u8{ 0x00, 0x3C, 0x00, 0x3C }; // F16 [1.0, 1.0]
    const block_data = [_]u8{ 0x00, 0x40, 0x00, 0x40 }; // F16 [2.0, 2.0]
    const good_sum = exlr8.unitXxh64(&trellis_data, &chan_data, &block_data, null);

    var target_bytes = [_]u8{ 0x00, 0x3C, 0x00, 0x3C };
    const shape = [_]usize{2};
    var targets = [_]exlr8.MutableTensorSlot{
        .{ .name = "experts.L000.Pk3.gate.su_block", .dtype = .f16, .shape = &shape, .data = &target_bytes },
    };
    const new_scale = [_]u8{ 0x00, 0x42, 0x00, 0x44 }; // F16 [3.0, 4.0]
    const good_ov = [_]exlr8.OverlayPatch{
        .{ .name = "experts.L000.Pk3.gate.su_block", .dtype = .f16, .shape = &shape, .bytes = &new_scale },
    };

    // Tampered base must fail BEFORE applying valid overlay.
    var bad_trellis = trellis_data;
    bad_trellis[0] ^= 0xFF;
    const bad_base = [_]exlr8.BaseUnitRef{
        .{ .name = "u0", .trellis_bytes = &bad_trellis, .chan_f16_bytes = &chan_data, .block_f16_bytes = &block_data, .expected_xxh64 = good_sum },
    };
    try std.testing.expectError(error.BaseChecksumMismatch, exlr8.verifyBaseAndApplyOverlays(&bad_base, &targets, &good_ov));
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0x00, 0x3C, 0x00, 0x3C }, &target_bytes);

    // Valid base + discrete override must be rejected.
    const good_base = [_]exlr8.BaseUnitRef{
        .{ .name = "u0", .trellis_bytes = &trellis_data, .chan_f16_bytes = &chan_data, .block_f16_bytes = &block_data, .expected_xxh64 = good_sum },
    };
    const disc_ov = [_]exlr8.OverlayPatch{
        .{ .name = "experts.L000.trellis.gate", .dtype = .f16, .shape = &shape, .bytes = &new_scale },
    };
    try std.testing.expectError(error.DiscreteCodeOverrideForbidden, exlr8.verifyBaseAndApplyOverlays(&good_base, &targets, &disc_ov));

    // NaN / Inf scale overlay must be rejected.
    const nan_scale = [_]u8{ 0x00, 0x7E, 0x00, 0x3C };
    const nan_ov = [_]exlr8.OverlayPatch{
        .{ .name = "experts.L000.Pk3.gate.su_block", .dtype = .f16, .shape = &shape, .bytes = &nan_scale },
    };
    try std.testing.expectError(error.NonFiniteOverlay, exlr8.verifyBaseAndApplyOverlays(&good_base, &targets, &nan_ov));

    // Shape & dtype mismatches rejected.
    const wrong_shape = [_]usize{1};
    try std.testing.expectError(error.OverlayShapeMismatch, exlr8.verifyBaseAndApplyOverlays(&good_base, &targets, &.{
        .{ .name = "experts.L000.Pk3.gate.su_block", .dtype = .f16, .shape = &wrong_shape, .bytes = new_scale[0..2] },
    }));
    try std.testing.expectError(error.OverlayDTypeMismatch, exlr8.verifyBaseAndApplyOverlays(&good_base, &targets, &.{
        .{ .name = "experts.L000.Pk3.gate.su_block", .dtype = .f32, .shape = &shape, .bytes = &new_scale },
    }));

    // Multi-patch atomicity: valid patch followed by failing patch leaves targets untouched.
    try std.testing.expectError(error.NonFiniteOverlay, exlr8.verifyBaseAndApplyOverlays(&good_base, &targets, &.{
        .{ .name = "experts.L000.Pk3.gate.su_block", .dtype = .f16, .shape = &shape, .bytes = &new_scale },
        .{ .name = "experts.L000.Pk3.gate.su_block", .dtype = .f16, .shape = &shape, .bytes = &nan_scale },
    }));
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0x00, 0x3C, 0x00, 0x3C }, &target_bytes);

    // Valid base + finite scale overlay succeeds and updates memory in-place.
    try std.testing.expectEqual(@as(usize, 1), try exlr8.verifyBaseAndApplyOverlays(&good_base, &targets, &good_ov));
    try std.testing.expectEqualSlices(u8, &new_scale, &target_bytes);

    // TP ownership partition completeness across TP=1..8 (routed + variable shared_U).
    const E: usize = 8;
    const U: usize = 18;
    const shared_U: usize = 48;
    for (1..9) |tp_w| {
        var counts: [8]usize = @splat(0);
        for (0..4) |layer| {
            for (0..E) |e| {
                for (0..U) |u| {
                    const r = try exlr8.unitOwnerRank(U, e, u, layer, tp_w);
                    try std.testing.expect(r < tp_w);
                    counts[r] += 1;
                }
            }
            for (0..shared_U) |su| {
                const r = try exlr8.sharedUnitOwnerRank(E, U, su, layer, tp_w);
                try std.testing.expect(r < tp_w);
                counts[r] += 1;
            }
        }
        var total: usize = 0;
        for (0..tp_w) |r| {
            try std.testing.expect(counts[r] > 0);
            total += counts[r];
        }
        try std.testing.expectEqual(@as(usize, 4 * (E * U + shared_U)), total);
    }

    // Overflowing K widths must be rejected (never wrap to a valid width like k3=12).
    try std.testing.expectError(error.InvalidKToken, exlr8.parseKToken("k1073741827"));
    try std.testing.expectError(error.InvalidKToken, exlr8.parseKToken("k1073741824p5"));
    try std.testing.expectError(
        error.InvalidKToken,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"layers\":{\"0\":{\"store\":\"k3\",\"k\":1073741827}}}"),
    );
    try std.testing.expectError(
        error.InvalidKToken,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"layers\":{\"0\":{\"store\":\"k3\",\"k\":4294967299}}}"),
    );

    // Invalid/out-of-range keys in `layers` / `experts` must be rejected instead of silently skipped.
    try std.testing.expectError(
        error.InvalidLayerIndex,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"layers\":{\"abc\":\"k3\"}}"),
    );
    try std.testing.expectError(
        error.InvalidLayerIndex,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"experts\":{\"4294967296\":\"k3\"}}"),
    );
    try std.testing.expectError(
        error.InvalidLayerIndex,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"layers\":{\"-1\":\"k3\"}}"),
    );

    // Oversized manifest integers must return InvalidManifest rather than trapping.
    try std.testing.expectError(
        error.InvalidManifest,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4294967296}"),
    );
    try std.testing.expectError(
        error.InvalidManifest,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"shared_U\":4294967296}"),
    );
    try std.testing.expectError(
        error.InvalidManifest,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"layers\":{\"0\":{\"store\":\"k3\",\"shared_u\":4294967296}}}"),
    );
    try std.testing.expectError(
        error.InvalidManifest,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"layers\":{\"0\":{\"store\":\"k3\",\"moe_intermediate_size\":4294967296}}}"),
    );
    try std.testing.expectError(
        error.InvalidManifest,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"moe_intermediate_sizes\":[4294967296],\"layers\":{\"0\":{\"store\":\"k3\"}}}"),
    );
    try std.testing.expectError(
        error.InvalidManifest,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"moe_intermediate_sizes\":{\"0\":4294967296},\"layers\":{\"0\":{\"store\":\"k3\"}}}"),
    );

    const slice_path = try exlr8.indexSliceRelPath(a, 4, "k3", 2);
    defer a.free(slice_path);
    try std.testing.expectEqualStrings("index-slices/tp4/k3/rank2.safetensors", slice_path);
    try std.testing.expectError(error.InvalidStoreName, exlr8.indexSliceRelPath(a, 4, "../evil", 0));
    try std.testing.expectError(error.InvalidStoreName, exlr8.indexSliceRelPath(a, 4, "k3/sub", 0));
    try std.testing.expectError(
        error.InvalidStoreName,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"layers\":{\"0\":\"../evil\"}}"),
    );
    try std.testing.expectError(
        error.InvalidStoreName,
        exlr8.parseManifestJson(a, "{\"format\":\"exlr8-v2-manifest\",\"version\":4,\"layers\":{\"0\":{\"store\":\"k3/../x\"}}}"),
    );

    // Dense int8 gG: accept [-127, 127], refuse -128 (0x80), refuse row-trellis and matrices-in-v2.
    var q8: [32]u8 = @splat(127);
    const s8 = [_]u8{ 0x00, 0x3C, 0x00, 0x38 }; // F16 [1.0, 0.5]
    try exlr8.validateDenseInt8Group(&q8, &s8, 16);
    q8[7] = 0x80; // -128
    try std.testing.expectError(error.Int8Negative128Forbidden, exlr8.validateDenseInt8Group(&q8, &s8, 16));
    try std.testing.expectError(error.UnsupportedDenseFormat, exlr8.DenseFormat.parse("row-trellis k3", false));
    try std.testing.expectError(error.MatricesInV2Forbidden, exlr8.DenseFormat.parse("int8 g32", true));

    // Mixed codebook metadata validation: preserve explicit IDs (out-of-order & sparse).
    const cbs = try exlr8.validateMixedCodebookFile(a, "2=mul1-f16; 0=pmcgx", &.{ 0, 2, 0 }, 2);
    defer a.free(cbs);
    try std.testing.expectEqual(@as(usize, 3), cbs.len);
    try std.testing.expectEqual(exlr8.CodebookKind.pmcgx, cbs[0].?.kind);
    try std.testing.expect(cbs[1] == null);
    try std.testing.expectEqual(exlr8.CodebookKind.mul1, cbs[2].?.kind);
    try std.testing.expect(cbs[2].?.f16_mode);

    // Colon separator + bare contiguous form both preserve exact ID indexing.
    const cbs_colon = try exlr8.validateMixedCodebookFile(a, "1:q7x; 0:mcg", &.{ 0, 1 }, 0);
    defer a.free(cbs_colon);
    try std.testing.expectEqual(exlr8.CodebookKind.mcg, cbs_colon[0].?.kind);
    try std.testing.expectEqual(exlr8.CodebookKind.q7x, cbs_colon[1].?.kind);

    const cbs_bare = try exlr8.validateMixedCodebookFile(a, "pmcgx; mul1-f16", &.{ 0, 1 }, 1);
    defer a.free(cbs_bare);
    try std.testing.expectEqual(exlr8.CodebookKind.pmcgx, cbs_bare[0].?.kind);
    try std.testing.expectEqual(exlr8.CodebookKind.mul1, cbs_bare[1].?.kind);

    // Missing/sparse hole ID, duplicate ID, invalid ID, and mixed implicit+explicit must fail.
    try std.testing.expectError(
        error.CodebookIdOutOfBounds,
        exlr8.validateMixedCodebookFile(a, "2=mul1-f16; 0=pmcgx", &.{ 0, 1 }, null),
    );
    try std.testing.expectError(
        error.CodebookIdOutOfBounds,
        exlr8.validateMixedCodebookFile(a, "0=pmcgx", &.{ 0, 2 }, null),
    );
    try std.testing.expectError(
        error.DuplicateCodebookId,
        exlr8.validateMixedCodebookFile(a, "0=pmcgx; 0=mul1", &.{0}, null),
    );
    try std.testing.expectError(
        error.InvalidCodebookId,
        exlr8.validateMixedCodebookFile(a, "abc=pmcgx", &.{}, null),
    );
    try std.testing.expectError(
        error.InvalidCodebookId,
        exlr8.validateMixedCodebookFile(a, "256=pmcgx", &.{}, null),
    );
    try std.testing.expectError(
        error.InvalidCodebookId,
        exlr8.validateMixedCodebookFile(a, "0=pmcgx; mul1", &.{0}, null),
    );
}

// ---------------------------------------------------------------------------
// EXLR8 v5 ABI checks, qheal sparse/low-rank validation, and FP64/FP32 oracle
// ---------------------------------------------------------------------------

const ErrorMetrics = struct {
    max_abs: f64,
    rel_l2: f64,
    cos_sim: f64,
};

fn computeErrorMetrics(ref: []const f64, got: []const f32) ErrorMetrics {
    std.debug.assert(ref.len == got.len);
    var max_abs: f64 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var got_sq: f64 = 0.0;
    var dot: f64 = 0.0;
    for (ref, got) |r, g_f32| {
        const g: f64 = @floatCast(g_f32);
        const d = @abs(g - r);
        if (d > max_abs) max_abs = d;
        diff_sq += d * d;
        ref_sq += r * r;
        got_sq += g * g;
        dot += r * g;
    }
    const rel_l2 = if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else @sqrt(diff_sq);
    const denom = @sqrt(ref_sq * got_sq);
    const cos_sim: f64 = if (denom > 0.0) (dot / denom) else (if (diff_sq == 0.0) @as(f64, 1.0) else @as(f64, 0.0));
    return .{ .max_abs = max_abs, .rel_l2 = rel_l2, .cos_sim = cos_sim };
}

fn oracleInvPlacement(r: usize, c: usize) usize {
    const t = ((c & 7) << 2) | ((r >> 1) & 3);
    const i = (r & 1) | ((r >> 2) & 2) | ((c >> 1) & 4);
    return (t << 3) | i;
}

fn roundEvenF32(x: f32) f32 {
    const lo = @floor(x);
    const frac = x - lo;
    if (frac < 0.5) return lo;
    if (frac > 0.5) return lo + 1.0;
    return if (@mod(lo, 2.0) == 0.0) lo else lo + 1.0;
}

/// Exact mirror of HIP/Metal `exlr8_round_f16_via_e4m3_f32`.
fn oracleRoundF16ViaE4m3F32(h_bits: u16) f32 {
    const sign: u32 = @as(u32, h_bits) & 0x8000;
    const mag: u32 = @as(u32, h_bits) & 0x7FFF;
    if (mag > 0x7C00) return @bitCast(@as(u32, 0x7FC0_0000));
    if (mag >= 0x5F00) return mxfp.f16BitsToF32(@intCast(sign | 0x5F00));
    if (mag < 0x2400) {
        const mag_f = mxfp.f16BitsToF32(@intCast(mag));
        const q = roundEvenF32(mag_f * 512.0) * (1.0 / 512.0);
        return if (sign != 0) -q else q;
    }
    const rounded: u32 = (mag + 0x003F + ((mag >> 7) & 1)) & 0xFF80;
    return mxfp.f16BitsToF32(@intCast(sign | rounded));
}

/// Exact mirror of HIP/Metal `exlr8_ring_read_bits`.
fn oracleRingReadBits(raw_bytes: []const u8, end_bit: usize, width: usize) u32 {
    const n_words = raw_bytes.len / 4;
    const total_bits = n_words * 32;
    var start_bit = end_bit + total_bits - width;
    if (start_bit >= total_bits) start_bit -= total_bits;
    const w0_idx = start_bit >> 5;
    const bit_off = start_bit & 31;
    const w0 = std.mem.readInt(u32, raw_bytes[w0_idx * 4 ..][0..4], .little);
    const mask: u32 = (@as(u32, 1) << @intCast(width)) - 1;
    if (bit_off + width <= 32) {
        return (w0 >> @intCast(32 - bit_off - width)) & mask;
    }
    const w1_idx = if (w0_idx + 1 == n_words) 0 else (w0_idx + 1);
    const w1 = std.mem.readInt(u32, raw_bytes[w1_idx * 4 ..][0..4], .little);
    const hi_bits = 32 - bit_off;
    const lo_bits = width - hi_bits;
    const hi = (w0 & ((@as(u32, 1) << @intCast(hi_bits)) - 1)) << @intCast(lo_bits);
    const lo = w1 >> @intCast(32 - lo_bits);
    return hi | lo;
}

/// Exact mirror of HIP/Metal `exlr8_fwht128_wave32` / `exlr8_fwht128_simd32`.
fn oracleFwht128Wave32(vec: *[128]f32) void {
    var v: [4][32]f32 = undefined;
    for (0..32) |lane| {
        v[0][lane] = vec[lane];
        v[1][lane] = vec[lane + 32];
        v[2][lane] = vec[lane + 64];
        v[3][lane] = vec[lane + 96];
    }
    inline for ([_]usize{ 1, 2, 4, 8, 16 }) |stride| {
        var next: [4][32]f32 = undefined;
        for (0..32) |lane| {
            const partner = lane ^ stride;
            const hi = (lane & stride) != 0;
            inline for (0..4) |q| {
                next[q][lane] = if (hi) (v[q][partner] - v[q][lane]) else (v[q][lane] + v[q][partner]);
            }
        }
        v = next;
    }
    const inv_sqrt128: f32 = 0.08838834764831844055;
    for (0..32) |lane| {
        const t0 = v[0][lane] + v[1][lane];
        const t1 = v[0][lane] - v[1][lane];
        const t2 = v[2][lane] + v[3][lane];
        const t3 = v[2][lane] - v[3][lane];
        vec[lane] = (t0 + t2) * inv_sqrt128;
        vec[lane + 32] = (t1 + t3) * inv_sqrt128;
        vec[lane + 64] = (t0 - t2) * inv_sqrt128;
        vec[lane + 96] = (t1 - t3) * inv_sqrt128;
    }
}

fn oracleDecodeElemF32(tile_bytes: []const u8, spec: exlr8.CodebookSpec, k_x4: u32, j: usize) f32 {
    switch (spec.kind) {
        .mcg => {
            const step = k_x4 / 4;
            const s: u16 = @truncate(oracleRingReadBits(tile_bytes, (j + 1) * step, 16));
            const x: u32 = ((@as(u32, s) *% exlr8.MCG_MUL) & exlr8.MCG_MASK) ^ exlr8.MCG_XOR;
            const lo: f16 = @bitCast(@as(u16, @truncate(x)));
            const hi: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
            const sum_bits: u16 = @bitCast(lo + hi);
            return if (spec.f16_mode) mxfp.f16BitsToF32(sum_bits) else oracleRoundF16ViaE4m3F32(sum_bits);
        },
        .mul1 => {
            const step = k_x4 / 4;
            const s: u16 = @truncate(oracleRingReadBits(tile_bytes, (j + 1) * step, 16));
            const x: u32 = @as(u32, s) *% exlr8.MUL1_MUL;
            const sb: u32 = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF);
            if (spec.f16_mode) {
                return @as(f32, @floatFromInt(@as(i32, @intCast(sb)) - 510)) * mxfp.f16BitsToF32(exlr8.C_MUL1_BITS);
            }
            const base: f16 = @floatFromInt(1024 + sb);
            const v_bits: u16 = @bitCast(@mulAdd(f16, base, exlr8.C_MUL1_F16, exlr8.D_MUL1_F16));
            return oracleRoundF16ViaE4m3F32(v_bits);
        },
        .pmcgx => {
            const step = k_x4 / 2;
            const p = j >> 1;
            const w = oracleRingReadBits(tile_bytes, (p + 1) * step, 20);
            const x1: u32 = ((w *% exlr8.MCG_MUL) & exlr8.MCG_MASK) ^ exlr8.MCG_XOR;
            const x2: u32 = ((w *% exlr8.PMCGX_MUL2) & exlr8.MCG_MASK) ^ exlr8.MCG_XOR;
            const b0: u16 = @bitCast(@as(f16, @bitCast(@as(u16, @truncate(x1)))) + @as(f16, @bitCast(@as(u16, @truncate(x2 >> 16)))));
            const b1: u16 = @bitCast(@as(f16, @bitCast(@as(u16, @truncate(x1 >> 16)))) + @as(f16, @bitCast(@as(u16, @truncate(x2)))));
            const bits = if ((j & 1) == 0) b0 else b1;
            return if (spec.f16_mode) mxfp.f16BitsToF32(bits) else oracleRoundF16ViaE4m3F32(bits);
        },
        .pmul1x => {
            const step = k_x4 / 2;
            const p = j >> 1;
            const w = oracleRingReadBits(tile_bytes, (p + 1) * step, 20);
            const x1: u32 = w *% exlr8.PMUL1X_MUL1;
            const x2: u32 = w *% exlr8.PMUL1X_MUL2;
            const s = if ((j & 1) == 0)
                (x1 & 0xFF) + ((x1 >> 8) & 0xFF) + ((x2 >> 16) & 0xFF) + ((x2 >> 24) & 0xFF)
            else
                ((x1 >> 16) & 0xFF) + ((x1 >> 24) & 0xFF) + (x2 & 0xFF) + ((x2 >> 8) & 0xFF);
            if (spec.f16_mode) {
                return @as(f32, @floatFromInt(@as(i32, @intCast(s)) - 510)) * mxfp.f16BitsToF32(exlr8.C_MUL1_BITS);
            }
            const base: f16 = @floatFromInt(1024 + s);
            const v_bits: u16 = @bitCast(@mulAdd(f16, base, exlr8.C_MUL1_F16, exlr8.D_MUL1_F16));
            return oracleRoundF16ViaE4m3F32(v_bits);
        },
        .q7x => {
            const q = j >> 2;
            const m = j & 3;
            const w = oracleRingReadBits(tile_bytes, (q + 1) * k_x4, 20);
            const x: u32 = w << 12;
            const mul: u32 = if (m < 2) exlr8.PMUL1X_MUL1 else exlr8.PMUL1X_MUL2;
            const h: u32 = @truncate((@as(u64, x) * @as(u64, mul)) >> 32);
            const shifted: u32 = if ((m & 1) != 0) (h >> 8) else h;
            return @floatFromInt(@as(i32, @intCast(@popCount(shifted & 0x3F))) - 3);
        },
    }
}

fn findSparseEntry(entries: []const exlr8.Hix2Exlr8SparseEntry, row: u32, col: u32) ?f32 {
    var lo: usize = 0;
    var hi: usize = entries.len;
    while (lo < hi) {
        const mid = lo + ((hi - lo) >> 1);
        const e = entries[mid];
        if (e.row < row or (e.row == row and e.col < col)) {
            lo = mid + 1;
        } else if (e.row > row or e.col > col) {
            hi = mid;
        } else {
            return e.value;
        }
    }
    return null;
}

fn loadF32OrF16Slice(bytes: []const u8, idx: usize, is_f32: bool) f32 {
    if (is_f32) {
        return @bitCast(std.mem.readInt(u32, bytes[idx * 4 ..][0..4], .little));
    }
    return mxfp.f16BitsToF32(std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little));
}

test "exlr8 ABI sizes, field offsets, placement inverse, E4M3FN fast path, and FWHT128 wave match" {
    // ABI struct sizes and offsets matching abi/common/hix2_exlr8_abi.h
    try std.testing.expectEqual(@as(u32, 5), exlr8.ABI_VERSION);
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(exlr8.Hix2Exlr8SparseEntry));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(exlr8.Hix2Exlr8SparseEntry, "row"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(exlr8.Hix2Exlr8SparseEntry, "col"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(exlr8.Hix2Exlr8SparseEntry, "value"));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(exlr8.Hix2Exlr8SparseEntry, "pad"));

    try std.testing.expectEqual(@as(usize, 64), @sizeOf(exlr8.Hix2Exlr8QhealOverlayDesc));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(exlr8.Hix2Exlr8QhealOverlayDesc, "n_rows"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(exlr8.Hix2Exlr8QhealOverlayDesc, "sparse_count"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(exlr8.Hix2Exlr8QhealOverlayDesc, "lora_alpha"));
    try std.testing.expectEqual(@as(usize, 44), @offsetOf(exlr8.Hix2Exlr8QhealOverlayDesc, "flags"));

    try std.testing.expectEqual(@as(usize, 64), @sizeOf(exlr8.Hix2Exlr8Desc));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(exlr8.Hix2Exlr8Desc, "n_rows"));
    try std.testing.expectEqual(@as(usize, 40), @offsetOf(exlr8.Hix2Exlr8Desc, "codebook"));
    try std.testing.expectEqual(@as(usize, 44), @offsetOf(exlr8.Hix2Exlr8Desc, "k_x4"));
    try std.testing.expectEqual(@as(usize, 48), @offsetOf(exlr8.Hix2Exlr8Desc, "layout"));
    try std.testing.expectEqual(@as(usize, 56), @offsetOf(exlr8.Hix2Exlr8Desc, "scalar_scale"));

    try std.testing.expectEqual(@as(usize, 32), @sizeOf(exlr8.Hix2Exlr8DequantArgs));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(exlr8.Hix2Exlr8MatmulArgs));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(exlr8.Hix2Exlr8QhealApplyArgs));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(exlr8.Hix2Exlr8MatmulArgs, "m_tokens"));
    try std.testing.expectEqual(@as(usize, 36), @offsetOf(exlr8.Hix2Exlr8QhealApplyArgs, "flags"));

    // Placement bijection: oracleInvPlacement(placementRowCol(j)) == j for all 0..255
    var seen: [256]bool = @splat(false);
    for (0..256) |j| {
        const rc = exlr8.placementRowCol(j);
        try std.testing.expect(rc.row < 16 and rc.col < 16);
        try std.testing.expectEqual(j, oracleInvPlacement(rc.row, rc.col));
        try std.testing.expect(!seen[rc.row * 16 + rc.col]);
        seen[rc.row * 16 + rc.col] = true;
    }

    // Exhaustive all-65,536 IEEE binary16 check for branchless E4M3FN round-trip
    for (0..65536) |bits_usize| {
        const bits: u16 = @intCast(bits_usize);
        const h: f16 = @bitCast(bits);
        const want: f32 = @floatCast(exlr8.roundF16ViaE4m3(h));
        const got: f32 = oracleRoundF16ViaE4m3F32(bits);
        if (std.math.isNan(want)) {
            try std.testing.expect(std.math.isNan(got));
        } else {
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        }
    }

    // Wave32 register-butterfly H128 matches exlr8.h128InplaceF32
    var ref_v: [128]f32 = undefined;
    var got_v: [128]f32 = undefined;
    for (0..128) |i| {
        const val: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.37) - 0.15;
        ref_v[i] = val;
        got_v[i] = val;
    }
    exlr8.h128InplaceF32(&ref_v);
    oracleFwht128Wave32(&got_v);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(ref_v[i], got_v[i], 1e-6);
    }
}

test "exlr8 qheal sparse and low-rank overlay validation rejects invalid inputs" {
    const shape_2d = [_]usize{ 4, 8 };
    const good_sparse = [_]exlr8.Hix2Exlr8SparseEntry{
        .{ .row = 0, .col = 1, .value = 0.25 },
        .{ .row = 0, .col = 7, .value = -1.5 },
        .{ .row = 3, .col = 0, .value = 2.0 },
    };
    try exlr8.validateQhealSparseOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .entries = &good_sparse,
        .expected_shape = &shape_2d,
    });

    // Out-of-bounds row/col
    try std.testing.expectError(error.OverlayIndexOutOfBounds, exlr8.validateQhealSparseOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .entries = &.{.{ .row = 4, .col = 0, .value = 1.0 }},
    }));
    try std.testing.expectError(error.OverlayIndexOutOfBounds, exlr8.validateQhealSparseOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .entries = &.{.{ .row = 0, .col = 8, .value = 1.0 }},
    }));

    // Duplicate & unsorted indices
    try std.testing.expectError(error.DuplicateOverlayIndex, exlr8.validateQhealSparseOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .entries = &.{
            .{ .row = 1, .col = 2, .value = 1.0 },
            .{ .row = 1, .col = 2, .value = 2.0 },
        },
    }));
    try std.testing.expectError(error.UnsortedOverlayIndex, exlr8.validateQhealSparseOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .entries = &.{
            .{ .row = 2, .col = 0, .value = 1.0 },
            .{ .row = 1, .col = 5, .value = 2.0 },
        },
    }));
    try std.testing.expectError(error.UnsortedOverlayIndex, exlr8.validateQhealSparseOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .entries = &.{
            .{ .row = 1, .col = 4, .value = 1.0 },
            .{ .row = 1, .col = 3, .value = 2.0 },
        },
    }));

    // Non-finite sparse values
    try std.testing.expectError(error.NonFiniteOverlay, exlr8.validateQhealSparseOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .entries = &.{.{ .row = 0, .col = 0, .value = std.math.nan(f32) }},
    }));
    try std.testing.expectError(error.NonFiniteOverlay, exlr8.validateQhealSparseOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .entries = &.{.{ .row = 0, .col = 0, .value = std.math.inf(f32) }},
    }));
    try std.testing.expectError(error.NonFiniteOverlay, exlr8.validateQhealSparseOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .entries = &.{.{ .row = 0, .col = 0, .value = -std.math.inf(f32) }},
    }));

    // Sparse shape/rank mismatches
    const shape_1d = [_]usize{32};
    const shape_wrong = [_]usize{ 4, 9 };
    try std.testing.expectError(error.OverlayRankMismatch, exlr8.validateQhealSparseOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .entries = &.{},
        .expected_shape = &shape_1d,
    }));
    try std.testing.expectError(error.OverlayShapeMismatch, exlr8.validateQhealSparseOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .entries = &.{},
        .expected_shape = &shape_wrong,
    }));
    try std.testing.expectError(error.OverlayShapeMismatch, exlr8.validateQhealSparseOverlay(.{
        .n_rows = 0,
        .k_cols = 8,
        .entries = &.{},
    }));

    // Low-rank overlay validation
    const a_shape = [_]usize{ 2, 8 };
    const b_shape = [_]usize{ 4, 2 };
    const a_f32 = [_]f32{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8 };
    const b_f32 = [_]f32{ 1.0, -0.5, 0.25, 0.75, -0.25, 0.5, 0.0, 1.0 };
    const good_lr = exlr8.QhealLowRankOverlay{
        .n_rows = 4,
        .k_cols = 8,
        .rank = 2,
        .alpha = 0.5,
        .dtype = .f32,
        .a_shape = &a_shape,
        .b_shape = &b_shape,
        .a_bytes = std.mem.sliceAsBytes(&a_f32),
        .b_bytes = std.mem.sliceAsBytes(&b_f32),
    };
    try exlr8.validateQhealLowRankOverlay(good_lr);
    try exlr8.validateQhealOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .sparse = .{ .n_rows = 4, .k_cols = 8, .entries = &good_sparse },
        .low_rank = good_lr,
    });

    // Reject rank == 0, rank > max_rank, non-finite alpha, bad dtype, rank/shape/byte-len mismatch
    var bad_lr = good_lr;
    bad_lr.rank = 0;
    try std.testing.expectError(error.OverlayRankMismatch, exlr8.validateQhealLowRankOverlay(bad_lr));
    bad_lr = good_lr;
    bad_lr.max_rank = 1;
    try std.testing.expectError(error.OverlayRankMismatch, exlr8.validateQhealLowRankOverlay(bad_lr));
    bad_lr = good_lr;
    bad_lr.alpha = std.math.inf(f32);
    try std.testing.expectError(error.NonFiniteOverlay, exlr8.validateQhealLowRankOverlay(bad_lr));
    bad_lr = good_lr;
    bad_lr.dtype = .bf16;
    try std.testing.expectError(error.OverlayDTypeMismatch, exlr8.validateQhealLowRankOverlay(bad_lr));
    bad_lr = good_lr;
    const shape_3d = [_]usize{ 1, 2, 8 };
    bad_lr.a_shape = &shape_3d;
    try std.testing.expectError(error.OverlayRankMismatch, exlr8.validateQhealLowRankOverlay(bad_lr));
    bad_lr = good_lr;
    bad_lr.b_shape = &shape_wrong;
    try std.testing.expectError(error.OverlayShapeMismatch, exlr8.validateQhealLowRankOverlay(bad_lr));
    bad_lr = good_lr;
    bad_lr.a_bytes = std.mem.sliceAsBytes(a_f32[0..15]);
    try std.testing.expectError(error.OverlayShapeMismatch, exlr8.validateQhealLowRankOverlay(bad_lr));

    // Reject NaN inside low-rank A and Inf inside f16 B
    var nan_a = a_f32;
    nan_a[5] = std.math.nan(f32);
    bad_lr = good_lr;
    bad_lr.a_bytes = std.mem.sliceAsBytes(&nan_a);
    try std.testing.expectError(error.NonFiniteOverlay, exlr8.validateQhealLowRankOverlay(bad_lr));

    var a_f16: [16]u16 = undefined;
    var b_f16: [8]u16 = undefined;
    for (&a_f16, 0..) |*x, i| x.* = mxfp.f32ToF16Bits(a_f32[i]);
    for (&b_f16, 0..) |*x, i| x.* = mxfp.f32ToF16Bits(b_f32[i]);
    try exlr8.validateQhealLowRankOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .rank = 2,
        .alpha = 0.5,
        .dtype = .f16,
        .a_shape = &a_shape,
        .b_shape = &b_shape,
        .a_bytes = std.mem.sliceAsBytes(&a_f16),
        .b_bytes = std.mem.sliceAsBytes(&b_f16),
    });
    b_f16[3] = 0x7C00; // +Inf in f16
    try std.testing.expectError(error.NonFiniteOverlay, exlr8.validateQhealLowRankOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .rank = 2,
        .alpha = 0.5,
        .dtype = .f16,
        .a_shape = &a_shape,
        .b_shape = &b_shape,
        .a_bytes = std.mem.sliceAsBytes(&a_f16),
        .b_bytes = std.mem.sliceAsBytes(&b_f16),
    }));

    // Combined overlay shape mismatch between parent and child
    try std.testing.expectError(error.OverlayShapeMismatch, exlr8.validateQhealOverlay(.{
        .n_rows = 4,
        .k_cols = 8,
        .sparse = .{ .n_rows = 5, .k_cols = 8, .entries = &good_sparse },
    }));
}

test "exlr8 CPU FP64/FP32 oracle verifies dequant, GEMV, GEMM, FWHT128, and qheal across all 5 codebooks" {
    const a = std.testing.allocator;
    const n_rows: usize = 32;
    const k_cols: usize = 128;
    const m_tokens: usize = 10; // exercises full 8-row tile + 2-row tail in GEMM
    const n_rt = n_rows / 16;
    const n_kt = k_cols / 16;
    const rank: usize = 3;
    const alpha: f32 = 0.25;
    const scalar_scale: f32 = 0.75;

    // Scales (f16)
    var row_scale_f16: [n_rows]u16 = undefined;
    var col_scale_f16: [k_cols]u16 = undefined;
    var tile_scale_f16: [n_rt * n_kt]u16 = undefined;
    for (&row_scale_f16, 0..) |*s, i| s.* = mxfp.f32ToF16Bits(0.5 + 0.03 * @as(f32, @floatFromInt(i)));
    for (&col_scale_f16, 0..) |*s, i| s.* = mxfp.f32ToF16Bits(0.6 + 0.01 * @as(f32, @floatFromInt(i % 29)));
    for (&tile_scale_f16, 0..) |*s, i| s.* = mxfp.f32ToF16Bits(0.75 + 0.05 * @as(f32, @floatFromInt(i % 7)));

    // Input activations X [m_tokens, k_cols] (f32)
    var x_f32: [m_tokens * k_cols]f32 = undefined;
    var x_eff_f64: [m_tokens * k_cols]f64 = undefined;
    for (0..m_tokens) |m| {
        var blk: [128]f32 = undefined;
        for (0..k_cols) |c| {
            const v: f32 = @sin(@as(f32, @floatFromInt(m * 131 + c * 17)) * 0.09) * 0.5;
            x_f32[m * k_cols + c] = v;
            blk[c] = v;
        }
        exlr8.h128InplaceF32(&blk);
        for (0..k_cols) |c| x_eff_f64[m * k_cols + c] = @floatCast(blk[c]);
    }

    // Validated sparse + low-rank qheal overlay (f32 + f16 low-rank check)
    const sp_entries = [_]exlr8.Hix2Exlr8SparseEntry{
        .{ .row = 0, .col = 3, .value = 0.75 },
        .{ .row = 0, .col = 127, .value = -0.5 },
        .{ .row = 15, .col = 64, .value = 1.25 },
        .{ .row = 31, .col = 0, .value = -0.625 },
    };
    var lora_a_f32: [rank * k_cols]f32 = undefined;
    var lora_b_f32: [n_rows * rank]f32 = undefined;
    var lora_a_f16: [rank * k_cols]u16 = undefined;
    var lora_b_f16: [n_rows * rank]u16 = undefined;
    for (&lora_a_f32, 0..) |*v, i| {
        v.* = @cos(@as(f32, @floatFromInt(i * 19 + 3)) * 0.07) * 0.2;
        lora_a_f16[i] = mxfp.f32ToF16Bits(v.*);
    }
    for (&lora_b_f32, 0..) |*v, i| {
        v.* = @sin(@as(f32, @floatFromInt(i * 23 + 5)) * 0.11) * 0.3;
        lora_b_f16[i] = mxfp.f32ToF16Bits(v.*);
    }
    const a_shape = [_]usize{ rank, k_cols };
    const b_shape = [_]usize{ n_rows, rank };
    try exlr8.validateQhealOverlay(.{
        .n_rows = n_rows,
        .k_cols = k_cols,
        .sparse = .{ .n_rows = n_rows, .k_cols = k_cols, .entries = &sp_entries },
        .low_rank = .{
            .n_rows = n_rows,
            .k_cols = k_cols,
            .rank = rank,
            .alpha = alpha,
            .dtype = .f32,
            .a_shape = &a_shape,
            .b_shape = &b_shape,
            .a_bytes = std.mem.sliceAsBytes(&lora_a_f32),
            .b_bytes = std.mem.sliceAsBytes(&lora_b_f32),
        },
    });

    const cases = [_]struct {
        spec: exlr8.CodebookSpec,
        k_x4: u32,
        layout: u32,
        sp_replace: bool,
        lora_f16: bool,
    }{
        .{ .spec = .{ .kind = .mcg, .f16_mode = false }, .k_x4 = 12, .layout = exlr8.LAYOUT_ROW_MAJOR_TILES, .sp_replace = false, .lora_f16 = false },
        .{ .spec = .{ .kind = .mcg, .f16_mode = true }, .k_x4 = 24, .layout = exlr8.LAYOUT_INPUT_MAJOR_TILES, .sp_replace = true, .lora_f16 = false },
        .{ .spec = .{ .kind = .mul1, .f16_mode = false }, .k_x4 = 12, .layout = exlr8.LAYOUT_ROW_MAJOR_TILES, .sp_replace = false, .lora_f16 = true },
        .{ .spec = .{ .kind = .mul1, .f16_mode = true }, .k_x4 = 16, .layout = exlr8.LAYOUT_INPUT_MAJOR_TILES, .sp_replace = true, .lora_f16 = false },
        .{ .spec = .{ .kind = .pmcgx, .f16_mode = false }, .k_x4 = 8, .layout = exlr8.LAYOUT_ROW_MAJOR_TILES, .sp_replace = false, .lora_f16 = false },
        .{ .spec = .{ .kind = .pmcgx, .f16_mode = true }, .k_x4 = 10, .layout = exlr8.LAYOUT_INPUT_MAJOR_TILES, .sp_replace = false, .lora_f16 = true },
        .{ .spec = .{ .kind = .pmul1x, .f16_mode = false }, .k_x4 = 6, .layout = exlr8.LAYOUT_ROW_MAJOR_TILES, .sp_replace = true, .lora_f16 = false },
        .{ .spec = .{ .kind = .pmul1x, .f16_mode = true }, .k_x4 = 24, .layout = exlr8.LAYOUT_INPUT_MAJOR_TILES, .sp_replace = false, .lora_f16 = true },
        .{ .spec = .{ .kind = .q7x, .f16_mode = false }, .k_x4 = 4, .layout = exlr8.LAYOUT_ROW_MAJOR_TILES, .sp_replace = true, .lora_f16 = false },
    };

    const w_ref_f64 = try a.alloc(f64, n_rows * k_cols);
    defer a.free(w_ref_f64);
    const w_got_f32 = try a.alloc(f32, n_rows * k_cols);
    defer a.free(w_got_f32);
    const w_healed_ref_f64 = try a.alloc(f64, n_rows * k_cols);
    defer a.free(w_healed_ref_f64);
    const w_healed_got_f32 = try a.alloc(f32, n_rows * k_cols);
    defer a.free(w_healed_got_f32);
    const y_ref_f64 = try a.alloc(f64, m_tokens * n_rows);
    defer a.free(y_ref_f64);
    const y_got_f32 = try a.alloc(f32, m_tokens * n_rows);
    defer a.free(y_got_f32);
    const y_split_got_f32 = try a.alloc(f32, m_tokens * n_rows);
    defer a.free(y_split_got_f32);

    const a_bytes = std.mem.sliceAsBytes(&lora_a_f32);
    const b_bytes = std.mem.sliceAsBytes(&lora_b_f32);
    const a_f16_bytes = std.mem.sliceAsBytes(&lora_a_f16);
    const b_f16_bytes = std.mem.sliceAsBytes(&lora_b_f16);

    for (cases, 0..) |c, ci| {
        const tbytes = exlr8.tileByteLen(c.k_x4);
        const tiles = try a.alloc(u8, n_rt * n_kt * tbytes);
        defer a.free(tiles);
        for (tiles, 0..) |*b, idx| b.* = @intCast((41 * idx + 17 * ci + 13) & 0xFF);

        // 1) FP64 reference dequant via normative exlr8.decodeTileF32
        var tile_out: [256]f32 = undefined;
        for (0..n_rt) |rt| {
            for (0..n_kt) |kt| {
                const t_idx = if (c.layout == exlr8.LAYOUT_INPUT_MAJOR_TILES)
                    kt * n_rt + rt
                else
                    rt * n_kt + kt;
                try exlr8.decodeTileF32(c.spec, c.k_x4, tiles[t_idx * tbytes ..][0..tbytes], &tile_out);
                const tsc: f64 = @floatCast(mxfp.f16BitsToF32(tile_scale_f16[rt * n_kt + kt]));
                for (0..16) |lr| {
                    const gr = rt * 16 + lr;
                    const rsc: f64 = @floatCast(mxfp.f16BitsToF32(row_scale_f16[gr]));
                    for (0..16) |lc| {
                        const gc = kt * 16 + lc;
                        const csc: f64 = @floatCast(mxfp.f16BitsToF32(col_scale_f16[gc]));
                        const wv: f64 = @floatCast(tile_out[lr * 16 + lc]);
                        w_ref_f64[gr * k_cols + gc] = wv * tsc * rsc * csc * @as(f64, @floatCast(scalar_scale));
                    }
                }
            }
        }

        // 2) Kernel-math FP32 dequant oracle (inverse placement + fast E4M3 + ring read)
        for (0..n_rows) |r| {
            const rt = r >> 4;
            const lr = r & 15;
            const row_scalar: f32 = mxfp.f16BitsToF32(row_scale_f16[r]) * scalar_scale;
            for (0..k_cols) |col| {
                const kt = col >> 4;
                const lc = col & 15;
                const t_idx = if (c.layout == exlr8.LAYOUT_INPUT_MAJOR_TILES)
                    kt * n_rt + rt
                else
                    rt * n_kt + kt;
                const w_cb = oracleDecodeElemF32(tiles[t_idx * tbytes ..][0..tbytes], c.spec, c.k_x4, oracleInvPlacement(lr, lc));
                const tsc = mxfp.f16BitsToF32(tile_scale_f16[rt * n_kt + kt]);
                const csc = mxfp.f16BitsToF32(col_scale_f16[col]);
                w_got_f32[r * k_cols + col] = w_cb * tsc * csc * row_scalar;
            }
        }
        const deq_m = computeErrorMetrics(w_ref_f64, w_got_f32);
        try std.testing.expect(deq_m.max_abs <= 1e-6);
        try std.testing.expect(deq_m.rel_l2 <= 1e-6);
        try std.testing.expect(deq_m.cos_sim >= 1.0 - 1e-12);

        // 3) Apply qheal overlay in weight mode (FP64 ref vs kernel-math FP32)
        const la_src = if (c.lora_f16) a_f16_bytes else a_bytes;
        const lb_src = if (c.lora_f16) b_f16_bytes else b_bytes;
        for (0..n_rows) |r| {
            for (0..k_cols) |col| {
                var lora_d64: f64 = 0.0;
                var lora_d32: f32 = 0.0;
                for (0..rank) |p| {
                    const bp32 = loadF32OrF16Slice(lb_src, r * rank + p, !c.lora_f16);
                    const ap32 = loadF32OrF16Slice(la_src, p * k_cols + col, !c.lora_f16);
                    lora_d64 += @as(f64, @floatCast(bp32)) * @as(f64, @floatCast(ap32));
                    lora_d32 = @mulAdd(f32, bp32, ap32, lora_d32);
                }
                lora_d64 *= @as(f64, @floatCast(alpha));
                lora_d32 *= alpha;
                const sp_hit = findSparseEntry(&sp_entries, @intCast(r), @intCast(col));
                const idx = r * k_cols + col;
                if (sp_hit) |sv| {
                    if (c.sp_replace) {
                        w_healed_ref_f64[idx] = @floatCast(sv);
                        w_healed_got_f32[idx] = sv;
                    } else {
                        w_healed_ref_f64[idx] = w_ref_f64[idx] + lora_d64 + @as(f64, @floatCast(sv));
                        w_healed_got_f32[idx] = w_got_f32[idx] + lora_d32 + sv;
                    }
                } else {
                    w_healed_ref_f64[idx] = w_ref_f64[idx] + lora_d64;
                    w_healed_got_f32[idx] = w_got_f32[idx] + lora_d32;
                }
            }
        }
        const qw_m = computeErrorMetrics(w_healed_ref_f64, w_healed_got_f32);
        try std.testing.expect(qw_m.max_abs <= 2e-6);
        try std.testing.expect(qw_m.rel_l2 <= 1e-6);
        try std.testing.expect(qw_m.cos_sim >= 1.0 - 1e-12);

        // 4) FP64 reference matmul Y = FWHT128(X) @ W_healed^T vs fused GEMV/GEMM oracle
        for (0..m_tokens) |m| {
            var x_rot: [128]f32 = undefined;
            @memcpy(&x_rot, x_f32[m * k_cols ..][0..128]);
            oracleFwht128Wave32(&x_rot);
            for (0..n_rows) |r| {
                var acc64: f64 = 0.0;
                var acc32: f32 = 0.0;
                var base32: f32 = 0.0;
                for (0..k_cols) |col| {
                    acc64 += x_eff_f64[m * k_cols + col] * w_healed_ref_f64[r * k_cols + col];
                    const wb = w_got_f32[r * k_cols + col];
                    base32 = @mulAdd(f32, wb, x_rot[col], base32);
                    const ws = if (findSparseEntry(&sp_entries, @intCast(r), @intCast(col))) |sv| blk: {
                        if (!c.sp_replace) break :blk wb + sv;
                        var l_elem: f32 = 0.0;
                        for (0..rank) |p| {
                            l_elem = @mulAdd(
                                f32,
                                loadF32OrF16Slice(lb_src, r * rank + p, !c.lora_f16),
                                loadF32OrF16Slice(la_src, p * k_cols + col, !c.lora_f16),
                                l_elem,
                            );
                        }
                        break :blk sv - l_elem * alpha;
                    } else wb;
                    acc32 = @mulAdd(f32, ws, x_rot[col], acc32);
                }
                var lora_out: f32 = 0.0;
                for (0..rank) |p| {
                    var ax: f32 = 0.0;
                    for (0..k_cols) |col| {
                        ax = @mulAdd(f32, loadF32OrF16Slice(la_src, p * k_cols + col, !c.lora_f16), x_rot[col], ax);
                    }
                    lora_out = @mulAdd(f32, loadF32OrF16Slice(lb_src, r * rank + p, !c.lora_f16), ax, lora_out);
                }
                lora_out *= alpha;
                y_ref_f64[m * n_rows + r] = acc64;
                y_got_f32[m * n_rows + r] = acc32 + lora_out;

                // Split additive qheal_apply output-mode check (when !sp_replace)
                if (!c.sp_replace) {
                    var sp_out: f32 = 0.0;
                    for (sp_entries) |e| {
                        if (e.row == r) sp_out = @mulAdd(f32, e.value, x_rot[e.col], sp_out);
                    }
                    y_split_got_f32[m * n_rows + r] = base32 + sp_out + lora_out;
                }
            }
        }
        const mm_m = computeErrorMetrics(y_ref_f64, y_got_f32);
        try std.testing.expect(mm_m.max_abs <= 1e-4);
        try std.testing.expect(mm_m.rel_l2 <= 1e-5);
        try std.testing.expect(mm_m.cos_sim >= 1.0 - 1e-9);

        if (!c.sp_replace) {
            const split_m = computeErrorMetrics(y_ref_f64, y_split_got_f32);
            try std.testing.expect(split_m.max_abs <= 1e-4);
            try std.testing.expect(split_m.rel_l2 <= 1e-5);
            try std.testing.expect(split_m.cos_sim >= 1.0 - 1e-9);
        }
    }
}
