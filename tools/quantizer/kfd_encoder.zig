// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! KFD/AQL-backed `BatchEncoder` for the V620 (gfx1030) quantizer path.
//!
//! `KfdBatchRuntime` opens the GPU through the existing `kfd_backend.Backend`,
//! loads the offline-compiled `fwht128.hsaco` and `viterbi_u24_k2p5.hsaco`
//! kernels with `Backend.loadKernelsFromDir`, and keeps reusable device buffers
//! for one batch of 16x16 (256-float) target tiles.
//!
//! `hi2_v62` applies the FWHT-128 input rotation and row scaling on the CPU
//! before filling `BatchEncoder` targets (the same prepared-target contract the
//! Metal batch path uses). The batch callback therefore dispatches only the
//! Viterbi kernel; re-running FWHT-128 over the 16x16 tiles would double-rotate
//! and mix rows, changing the HI2 format semantics. Both HSACO files are still
//! loaded by `Backend.loadKernelsFromDir` so the backend verifies the complete
//! quantizer kernel pair.

const std = @import("std");
const kfd_backend = @import("kfd_backend");
const hi2_v62 = @import("hi2_v62");

/// `kir_hip_viterbi_u24_k2p5` implements HI2 codec 2 (`u24_tri_k2p5`):
/// 10-step u24 trellis, 20 packed words per tile.
pub const KFD_CODEC_ID: u8 = 2;

const TILE_ELEMS: usize = @intCast(kfd_backend.VITERBI_TILE_ELEMS);
const TILE_WORDS: usize = @intCast(kfd_backend.VITERBI_WORDS_PER_TILE);

/// Owns the KFD backend, loaded kernels, and reusable device buffers for
/// batched Viterbi encoding. Dispatches are synchronous on the backend queue.
pub const KfdBatchRuntime = struct {
    backend: kfd_backend.Backend,
    src_buf: ?kfd_backend.GpuBuf = null,
    q_buf: ?kfd_backend.GpuBuf = null,
    words_buf: ?kfd_backend.GpuBuf = null,

    /// Initializes the KFD device/queue and loads the quantizer HSACO pair from
    /// `hsaco_dir` (`<dir>/<gfx>/<file>` or `<dir>/<file>`).
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        hsaco_dir: []const u8,
    ) !KfdBatchRuntime {
        var backend = try kfd_backend.Backend.init(allocator, .{
            .arch_filter = "gfx1030",
        });
        errdefer backend.deinit();
        try backend.loadKernelsFromDir(allocator, io, hsaco_dir);
        return .{ .backend = backend };
    }

    pub fn deinit(self: *KfdBatchRuntime) void {
        if (self.src_buf) |buf| self.backend.freeMem(buf);
        if (self.q_buf) |buf| self.backend.freeMem(buf);
        if (self.words_buf) |buf| self.backend.freeMem(buf);
        self.src_buf = null;
        self.q_buf = null;
        self.words_buf = null;
        self.backend.deinit();
        self.* = undefined;
    }

    pub fn encoder(self: *KfdBatchRuntime) hi2_v62.BatchEncoder {
        return .{
            .ctx = @ptrCast(self),
            .encode_fn = encodeBatch,
        };
    }

    /// Returns a device buffer of at least `bytes` bytes, growing the cached
    /// slot when a larger batch needs it. `host_pinned` (GTT, host-mapped)
    /// avoids the blit kernel dependency that the quantizer module does not
    /// embed.
    fn ensureBuffer(
        self: *KfdBatchRuntime,
        slot: *?kfd_backend.GpuBuf,
        bytes: usize,
    ) !kfd_backend.GpuBuf {
        if (slot.*) |buf| {
            if (buf.size >= bytes) return buf;
        }
        const new_buf = try self.backend.allocMem(bytes, .host_pinned);
        if (slot.*) |old| self.backend.freeMem(old);
        slot.* = new_buf;
        return new_buf;
    }

    /// `BatchEncoder.encode_fn`: encodes `targets` (`[n_tiles, 256]` f32,
    /// already FWHT-rotated and row-scaled by `hi2_v62`) into `q_tiles`
    /// (`[n_tiles, 256]` i8) and `words` (`[n_tiles, 20]` u32).
    pub fn encodeBatch(
        ctx: ?*anyopaque,
        cid: u8,
        targets: []const f32,
        q_tiles: []i8,
        words: []u32,
    ) anyerror!void {
        const self: *KfdBatchRuntime = @ptrCast(@alignCast(ctx orelse return error.MissingKfdContext));
        if (cid != KFD_CODEC_ID) return error.UnsupportedKfdCodec;
        if (targets.len == 0 or targets.len % TILE_ELEMS != 0) return error.InvalidKfdBatchShape;
        const n_tiles = targets.len / TILE_ELEMS;
        if (n_tiles > std.math.maxInt(u32)) return error.InvalidKfdBatchShape;
        if (q_tiles.len != targets.len) return error.InvalidKfdBatchShape;
        if (words.len != n_tiles * TILE_WORDS) return error.InvalidKfdBatchShape;

        const src_bytes = targets.len * @sizeOf(f32);
        const q_bytes = q_tiles.len * @sizeOf(i8);
        const words_bytes = words.len * @sizeOf(u32);

        const src_buf = try self.ensureBuffer(&self.src_buf, src_bytes);
        const q_buf = try self.ensureBuffer(&self.q_buf, q_bytes);
        const words_buf = try self.ensureBuffer(&self.words_buf, words_bytes);

        try self.backend.copyH2D(src_buf, 0, std.mem.sliceAsBytes(targets));
        try self.backend.dispatchViterbi(.{
            .src_va = src_buf.va,
            .qout_va = q_buf.va,
            .words_va = words_buf.va,
            .num_tiles = @intCast(n_tiles),
        });
        try self.backend.copyD2H(q_buf, 0, std.mem.sliceAsBytes(q_tiles));
        try self.backend.copyD2H(words_buf, 0, std.mem.sliceAsBytes(words));
    }
};
