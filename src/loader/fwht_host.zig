// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Shared host-side orthonormal Sylvester FWHT and sign-flip helpers used by
//! `hi2_repack`, `hi2_v5`, `hi2_v6`, `hi4_dequant`, `fitq`, and `fitq2`.
//!
//! Std-only so standalone loader test targets can import it as a sibling file.

const std = @import("std");

pub const HASH_MUL: u32 = 2654435761;
pub const INV_SQRT128_F32: f32 = 0.08838834764831845; // 1 / sqrt(128)

/// Rademacher sign PRNG (`(seed ^ idx) * HASH_MUL` high bit -> -1.0 / +1.0).
pub inline fn pwSgnF64(idx: u32, seed: u32) f64 {
    const h: u32 = (seed ^ idx) *% HASH_MUL;
    return if ((h >> 31) != 0) -1.0 else 1.0;
}

/// Core unnormalized Sylvester Hadamard butterfly in FP64 with element `stride`.
inline fn butterflyF64(x: []f64, block: usize, stride: usize) void {
    var h: usize = 1;
    while (h < block) : (h <<= 1) {
        var i: usize = 0;
        while (i < block) : (i += 2 * h) {
            for (0..h) |j| {
                const a = x[(i + j) * stride];
                const b = x[(i + j + h) * stride];
                x[(i + j) * stride] = a + b;
                x[(i + j + h) * stride] = a - b;
            }
        }
    }
}

/// Orthonormal Sylvester FWHT on one contiguous block of length `block` (`* (1/sqrt(block))`).
pub fn fwhtOrthoInplaceF64(block_vec: []f64) void {
    const n = block_vec.len;
    std.debug.assert(n > 0 and std.math.isPowerOfTwo(n));
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(n)));
    butterflyF64(block_vec, n, 1);
    for (block_vec) |*v| v.* *= scale;
}

/// Orthonormal Sylvester FWHT in FP64 across contiguous blocks of size `block`.
pub fn fwhtBlocksInplaceF64(vec: []f64, block: usize) void {
    if (block <= 1) return;
    std.debug.assert((vec.len % block) == 0 and std.math.isPowerOfTwo(block));
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(block)));
    var blk: usize = 0;
    while (blk < vec.len) : (blk += block) {
        const s = vec[blk..][0..block];
        butterflyF64(s, block, 1);
        for (s) |*v| v.* *= scale;
    }
}

/// Validating variant of `fwhtBlocksInplaceF64` (matches FITQ v1 error contract).
pub fn fwhtBlocksInplaceCheckedF64(vec: []f64, block: u32) !void {
    if (block <= 1) return;
    if (!std.math.isPowerOfTwo(block) or (vec.len % block) != 0) return error.InvalidHadamardBlock;
    fwhtBlocksInplaceF64(vec, @intCast(block));
}

/// Orthonormal Sylvester FWHT on one block of length `block` at element `stride`,
/// dividing by `sqrt(block)` to preserve FITQ 2.0 reference rounding bit-for-bit.
pub fn fwhtStridedDivInplaceF64(x: []f64, block: usize, stride: usize) void {
    butterflyF64(x, block, stride);
    const root = @sqrt(@as(f64, @floatFromInt(block)));
    for (0..block) |j| x[j * stride] /= root;
}

/// Orthonormal 128-wide Sylvester FWHT in FP32 (for HI4 pack-time fallback).
pub fn fwht128InplaceF32(v: *[128]f32) void {
    var len: usize = 1;
    while (len < 128) : (len *= 2) {
        var i: usize = 0;
        while (i < 128) : (i += 2 * len) {
            var j: usize = 0;
            while (j < len) : (j += 1) {
                const a = v[i + j];
                const b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (v) |*x| x.* *= INV_SQRT128_F32;
}

/// Apply LSB-first `u32` sign-flip bitmap in place (`1` -> negate).
pub fn applySignBitsInplaceF64(vec: []f64, sign_words: []const u32) void {
    for (vec, 0..) |*v, idx| {
        const bit = (sign_words[idx >> 5] >> @intCast(idx & 31)) & 1;
        if (bit != 0) v.* = -v.*;
    }
}

/// Read sign bit `i` from a little-endian `u32` sign stream stored as bytes (`1` -> `-1`).
pub inline fn signBitFromBytes(bits: []const u8, i: usize) u1 {
    const word = std.mem.readInt(u32, bits[(i / 32) * 4 ..][0..4], .little);
    return @truncate(word >> @intCast(i % 32));
}
