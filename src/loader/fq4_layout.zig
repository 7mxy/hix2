//! Coalesced `ktile32` weight layout helpers for native `fractional_q4` (`fq4`).
//!
//! Layout `HIX2_FQ4_LAYOUT_KTILE32` preserves exact byte counts (zero extra VRAM)
//! while aligning Wave32 lanes `0..31` to contiguous 512B (`uint4` x 32 lanes)
//! packed weight loads and contiguous 64B (`uint16` x 32 lanes) scale/offset loads:
//! - `packed`: `[N/32][K/256][8 (kt2)][32 (n32)]` of `uint4` (`16B` = 32 cols/row)
//! - `scale` / `offset`: `[N/32][K/256][32 (n32)]` of `uint16` (FP16)

const std = @import("std");
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const arena_mod = @import("../mem/arena.zig");

pub fn canUseKTile32(n_rows: u32, k_cols: u32, group_size: u32) bool {
    return group_size == abi.HIX2_FQ4_GROUP_SIZE and
        n_rows > 0 and
        k_cols > 0 and
        (n_rows % 32) == 0 and
        (k_cols % 256) == 0;
}

/// Repacks a contiguous `[t32_begin .. t32_end)` slice of row-major packed weights
/// (`[n_rows, k_cols/2]`) into `ktile32` order `[t32_count][K/256][8][32][16B]`.
pub fn repackPackedSlabToKTile32(
    dst_slab: []u8,
    src_rows: []const u8,
    t32_begin: usize,
    t32_count: usize,
    k_cols: u32,
) void {
    const n_grp: usize = @intCast(k_cols / 256);
    const k_pk_bytes: usize = @intCast(k_cols / 2);
    const slab_bytes: usize = t32_count * 32 * k_pk_bytes;
    std.debug.assert(dst_slab.len == slab_bytes);
    for (0..t32_count) |lt| {
        const t32 = t32_begin + lt;
        for (0..n_grp) |g| {
            const grp_base = (lt * n_grp + g) * 8;
            for (0..8) |kt2| {
                const dst_blk = (grp_base + kt2) * 32;
                const col_byte = g * 128 + kt2 * 16;
                for (0..32) |n32| {
                    const row = t32 * 32 + n32;
                    const s_off = row * k_pk_bytes + col_byte;
                    const d_off = (dst_blk + n32) * 16;
                    @memcpy(dst_slab[d_off .. d_off + 16], src_rows[s_off .. s_off + 16]);
                }
            }
        }
    }
}

pub fn repackPackedToKTile32(dst: []u8, src: []const u8, n_rows: u32, k_cols: u32) void {
    std.debug.assert(canUseKTile32(n_rows, k_cols, abi.HIX2_FQ4_GROUP_SIZE));
    const nt32: usize = @intCast(n_rows / 32);
    std.debug.assert(src.len == @as(usize, n_rows) * @as(usize, k_cols / 2));
    repackPackedSlabToKTile32(dst, src, 0, nt32, k_cols);
}

pub fn repackGroupMetaToKTile32(dst_bytes: []u8, src_bytes: []const u8, n_rows: u32, n_grp: u32) void {
    std.debug.assert((n_rows % 32) == 0);
    const nt32: usize = @intCast(n_rows / 32);
    const ng: usize = @intCast(n_grp);
    std.debug.assert(src_bytes.len == @as(usize, n_rows) * ng * 2);
    std.debug.assert(dst_bytes.len == src_bytes.len);
    for (0..nt32) |t32| {
        for (0..ng) |g| {
            const d_grp_off = (t32 * ng + g) * 32 * 2;
            for (0..32) |n32| {
                const row = t32 * 32 + n32;
                const s_off = (row * ng + g) * 2;
                const d_off = d_grp_off + n32 * 2;
                dst_bytes[d_off] = src_bytes[s_off];
                dst_bytes[d_off + 1] = src_bytes[s_off + 1];
            }
        }
    }
}

/// Allocates VRAM once and streams repacked `ktile32` weights with bounded (`<= 16 MiB`)
/// host staging memory, avoiding duplicate peak VRAM or huge transient host allocations.
pub fn allocUploadKTile32(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    packed_src: []const u8,
    scale_src_f16: []const u8,
    offset_src_f16: []const u8,
    n_rows: u32,
    k_cols: u32,
    group_size: u32,
    alignment: usize,
) !abi.Hix2Fq4Desc {
    if (!canUseKTile32(n_rows, k_cols, group_size)) {
        const pk_va = (try arena.allocUpload(device, packed_src, alignment)).va;
        const sc_va = (try arena.allocUpload(device, scale_src_f16, alignment)).va;
        const off_va = (try arena.allocUpload(device, offset_src_f16, alignment)).va;
        return .{
            .packed_va = pk_va,
            .scale_va = sc_va,
            .offset_va = off_va,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .group_size = group_size,
            .layout = abi.HIX2_FQ4_LAYOUT_ROW_MAJOR,
        };
    }

    const n_grp: u32 = k_cols / group_size;
    const nt32: usize = @intCast(n_rows / 32);
    const t32_bytes: usize = 32 * @as(usize, k_cols / 2);
    const max_slab_bytes: usize = 16 * 1024 * 1024;
    const slab_t32: usize = @min(nt32, @max(@as(usize, 1), max_slab_bytes / t32_bytes));

    const pk_slice = try arena.alloc(@max(packed_src.len, 64), alignment);
    const host_slab = try allocator.alloc(u8, slab_t32 * t32_bytes);
    defer allocator.free(host_slab);

    var t_idx: usize = 0;
    while (t_idx < nt32) {
        const cnt = @min(slab_t32, nt32 - t_idx);
        const dst_slice = host_slab[0 .. cnt * t32_bytes];
        repackPackedSlabToKTile32(dst_slice, packed_src, t_idx, cnt, k_cols);
        try device.copyH2D(arena.buf, pk_slice.offset + t_idx * t32_bytes, dst_slice);
        t_idx += cnt;
    }

    const sc_repack = try allocator.alloc(u8, scale_src_f16.len);
    defer allocator.free(sc_repack);
    repackGroupMetaToKTile32(sc_repack, scale_src_f16, n_rows, n_grp);
    const sc_slice = try arena.allocUpload(device, sc_repack, alignment);

    // Reuse `sc_repack` buffer since offset has identical byte length to scale.
    repackGroupMetaToKTile32(sc_repack, offset_src_f16, n_rows, n_grp);
    const off_slice = try arena.allocUpload(device, sc_repack, alignment);

    return .{
        .packed_va = pk_slice.va,
        .scale_va = sc_slice.va,
        .offset_va = off_slice.va,
        .n_rows = n_rows,
        .k_cols = k_cols,
        .group_size = group_size,
        .layout = abi.HIX2_FQ4_LAYOUT_KTILE32,
    };
}

test "fq4 ktile32 repack matches element addressing and preserves exact size" {
    const N: u32 = 64;
    const K: u32 = 512;
    const n_grp: u32 = K / 256;
    const pk_src = try std.testing.allocator.alloc(u8, N * (K / 2));
    defer std.testing.allocator.free(pk_src);
    const pk_dst = try std.testing.allocator.alloc(u8, N * (K / 2));
    defer std.testing.allocator.free(pk_dst);

    for (0..N) |r| {
        for (0..(K / 2)) |c| {
            pk_src[r * (K / 2) + c] = @truncate((r * 131 + c * 17) & 0xFF);
        }
    }
    repackPackedToKTile32(pk_dst, pk_src, N, K);

    for (0..N) |r| {
        const t32 = r / 32;
        const n32 = r % 32;
        for (0..n_grp) |g| {
            for (0..8) |kt2| {
                const dst_off = (((t32 * n_grp + g) * 8 + kt2) * 32 + n32) * 16;
                const src_off = r * (K / 2) + g * 128 + kt2 * 16;
                try std.testing.expectEqualSlices(u8, pk_src[src_off .. src_off + 16], pk_dst[dst_off .. dst_off + 16]);
            }
        }
    }

    const meta_src = try std.testing.allocator.alloc(u8, N * n_grp * 2);
    defer std.testing.allocator.free(meta_src);
    const meta_dst = try std.testing.allocator.alloc(u8, N * n_grp * 2);
    defer std.testing.allocator.free(meta_dst);
    for (0..N * n_grp) |i| {
        std.mem.writeInt(u16, meta_src[i * 2 ..][0..2], @truncate(i + 1), .little);
    }
    repackGroupMetaToKTile32(meta_dst, meta_src, N, n_grp);
    for (0..N) |r| {
        const t32 = r / 32;
        const n32 = r % 32;
        for (0..n_grp) |g| {
            const dst_off = ((t32 * n_grp + g) * 32 + n32) * 2;
            const src_off = (r * n_grp + g) * 2;
            try std.testing.expectEqualSlices(u8, meta_src[src_off .. src_off + 2], meta_dst[dst_off .. dst_off + 2]);
        }
    }
}
