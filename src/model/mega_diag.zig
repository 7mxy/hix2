const std = @import("std");
const abi = @import("abi");

pub const MIN_DIAG_BYTES: usize = (abi.HIX2_MEGA_DIAG_AUX_WORD_OFF + 1) * @sizeOf(u32);

pub const MegaAbortDiag = struct {
    kind: u32,
    phase: u32,
    cta: u32,
    gen: u32,
    ctr: u32,
    aux: u32,
    has_snapshot: bool = false,

    pub fn kindName(self: MegaAbortDiag) []const u8 {
        return if (self.kind == abi.HIX2_MEGA_ABORT_ROUTER) "router" else "grid";
    }
};

pub fn decode(gen_bytes: []const u8) ?MegaAbortDiag {
    if (gen_bytes.len < MIN_DIAG_BYTES) return null;
    const kind = std.mem.readInt(u32, gen_bytes[abi.HIX2_MEGA_ABORT_BYTE_OFF..][0..4], .little);
    if (kind == 0) return null;
    const tag = std.mem.readInt(u32, gen_bytes[abi.HIX2_MEGA_DIAG_TAG_WORD_OFF * 4 ..][0..4], .little);
    const gen = std.mem.readInt(u32, gen_bytes[abi.HIX2_MEGA_DIAG_GEN_WORD_OFF * 4 ..][0..4], .little);
    const ctr = std.mem.readInt(u32, gen_bytes[abi.HIX2_MEGA_DIAG_CTR_WORD_OFF * 4 ..][0..4], .little);
    const aux = std.mem.readInt(u32, gen_bytes[abi.HIX2_MEGA_DIAG_AUX_WORD_OFF * 4 ..][0..4], .little);
    return .{
        .kind = kind,
        .phase = tag >> 16,
        .cta = tag & 0xFFFF,
        .gen = gen,
        .ctr = ctr,
        .aux = aux,
        .has_snapshot = (tag | gen | ctr | aux) != 0,
    };
}

pub fn logAbort(label: []const u8, dev_idx: u32, diag: MegaAbortDiag) void {
    if (!diag.has_snapshot) {
        std.log.err(
            "{s} barrier abort: dev={d} kind={s}({d}) snapshot=false",
            .{ label, dev_idx, diag.kindName(), diag.kind },
        );
        return;
    }
    std.log.err(
        "{s} barrier abort: dev={d} kind={s}({d}) phase={d} cta={d} gen={d} ctr={d} aux={d}",
        .{ label, dev_idx, diag.kindName(), diag.kind, diag.phase, diag.cta, diag.gen, diag.ctr, diag.aux },
    );
}

test "MegaAbortDiag decodes grid and router snapshots and rejects short/zero buffers" {
    var short: [abi.HIX2_MEGA_ABORT_BYTE_OFF]u8 = @splat(0);
    try std.testing.expect(decode(&short) == null);

    var gen: [abi.HIX2_MEGA_SYNC_BYTES]u8 = @splat(0);
    try std.testing.expect(decode(&gen) == null);

    // Marker-only abort (no diagnostic snapshot words written).
    std.mem.writeInt(u32, gen[abi.HIX2_MEGA_ABORT_BYTE_OFF..][0..4], abi.HIX2_MEGA_ABORT_GRID, .little);
    const marker = decode(&gen).?;
    try std.testing.expectEqualStrings("grid", marker.kindName());
    try std.testing.expect(!marker.has_snapshot);

    std.mem.writeInt(u32, gen[abi.HIX2_MEGA_DIAG_TAG_WORD_OFF * 4 ..][0..4], (7 << 16) | 12, .little);
    std.mem.writeInt(u32, gen[abi.HIX2_MEGA_DIAG_GEN_WORD_OFF * 4 ..][0..4], 99, .little);
    std.mem.writeInt(u32, gen[abi.HIX2_MEGA_DIAG_CTR_WORD_OFF * 4 ..][0..4], 1024, .little);
    std.mem.writeInt(u32, gen[abi.HIX2_MEGA_DIAG_AUX_WORD_OFF * 4 ..][0..4], 55, .little);

    const g = decode(&gen).?;
    try std.testing.expectEqualStrings("grid", g.kindName());
    try std.testing.expect(g.has_snapshot);
    try std.testing.expectEqual(@as(u32, 7), g.phase);
    try std.testing.expectEqual(@as(u32, 12), g.cta);
    try std.testing.expectEqual(@as(u32, 99), g.gen);
    try std.testing.expectEqual(@as(u32, 1024), g.ctr);
    try std.testing.expectEqual(@as(u32, 55), g.aux);

    std.mem.writeInt(u32, gen[abi.HIX2_MEGA_ABORT_BYTE_OFF..][0..4], abi.HIX2_MEGA_ABORT_ROUTER, .little);
    const r = decode(&gen).?;
    try std.testing.expectEqualStrings("router", r.kindName());
    try std.testing.expect(r.has_snapshot);
}
