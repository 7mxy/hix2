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
