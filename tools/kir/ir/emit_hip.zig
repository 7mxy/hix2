//! Deterministic Wave32 HIP C++ emitter for `tools/kir/ir/`.
//!
//! Emits clean C++17 / HIP code built directly on:
//!   - `hix2_kir_math.h`
//!   - `hix2_kir_reduce.h`
//!   - `hix2_kir_norm.h`
//!   - `hix2_kir_sched.h`
//!   - `hix2_kir::kTargetArch`
//!
//! Invariants guaranteed by construction:
//!   - 0 raw architecture `#ifdef`s
//!   - 0 `flat_load_` / `flat_store_` (all global pointers use `G_PTR`/`G_CPTR`)
//!   - 0 `v_movrel`

const std = @import("std");
const ast = @import("ast.zig");

fn appendFmt(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !void {
    const s = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(s);
    try buf.appendSlice(allocator, s);
}

fn appendIndent(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, depth: usize) !void {
    var i: usize = 0;
    while (i < depth) : (i += 1) {
        try buf.appendSlice(allocator, "    ");
    }
}

fn appendFloatLit(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, v: f32) !void {
    const s = try std.fmt.allocPrint(allocator, "{d}", .{@as(f64, v)});
    defer allocator.free(s);
    try buf.appendSlice(allocator, s);
    var has_dot_or_exp = false;
    for (s) |c| {
        if (c == '.' or c == 'e' or c == 'E') {
            has_dot_or_exp = true;
            break;
        }
    }
    if (!has_dot_or_exp) {
        try buf.appendSlice(allocator, ".0");
    }
    try buf.append(allocator, 'f');
}

fn storageCppType(dtype: ast.DType) []const u8 {
    return switch (dtype) {
        .f16 => "uint16_t",
        .f32 => "float",
        .i32 => "int32_t",
        .u32 => "uint32_t",
        .bool => "bool",
        .vec4_u32 => "uint4",
        .vec4_f32 => "float4",
    };
}

fn computeCppType(dtype: ast.DType) []const u8 {
    return switch (dtype.computeType()) {
        .f32 => "float",
        .i32 => "int32_t",
        .u32 => "uint32_t",
        .bool => "bool",
        .vec4_u32 => "uint4",
        .vec4_f32 => "float4",
        .f16 => unreachable,
    };
}

fn vec4LaneSuffix(lane: u8) []const u8 {
    return switch (lane) {
        0 => "x",
        1 => "y",
        2 => "z",
        3 => "w",
        else => unreachable,
    };
}

fn emitSharedWaveK1Helpers(buf: *std.ArrayList(u8), allocator: std.mem.Allocator) !void {
    try buf.appendSlice(allocator,
        \\template <typename VecT, typename ScalarT>
        \\__device__ __forceinline__ VecT kir_ir_load_vec4_cached(G_CPTR(ScalarT) p, uint32_t idx) {
        \\    return reinterpret_cast<G_CPTR(VecT)>(p)[idx];
        \\}
        \\
        \\template <typename VecT, typename ScalarT>
        \\__device__ __forceinline__ VecT kir_ir_load_vec4_nt(G_CPTR(ScalarT) p, uint32_t idx) {
        \\    G_CPTR(VecT) vp = reinterpret_cast<G_CPTR(VecT)>(p);
        \\    if constexpr (hix2_kir::kTargetArch.has_mall()) {
        \\        return __builtin_nontemporal_load(&vp[idx]);
        \\    }
        \\    return vp[idx];
        \\}
        \\
        \\template <typename VecT, typename ScalarT>
        \\__device__ __forceinline__ VecT kir_ir_load_vec4_dlc(G_CPTR(ScalarT) p, uint32_t idx) {
        \\    G_CPTR(VecT) vp = reinterpret_cast<G_CPTR(VecT)>(p);
        \\    if constexpr (hix2_kir::kTargetArch.l3_infinity_cache_mb > 0) {
        \\        return __builtin_nontemporal_load(&vp[idx]);
        \\    }
        \\    return vp[idx];
        \\}
        \\
        \\template <typename VecT, typename ScalarT>
        \\__device__ __forceinline__ void kir_ir_store_vec4_cached(G_PTR(ScalarT) p, uint32_t idx, VecT v) {
        \\    reinterpret_cast<G_PTR(VecT)>(p)[idx] = v;
        \\}
        \\
        \\template <typename VecT, typename ScalarT>
        \\__device__ __forceinline__ void kir_ir_store_vec4_nt(G_PTR(ScalarT) p, uint32_t idx, VecT v) {
        \\    G_PTR(VecT) vp = reinterpret_cast<G_PTR(VecT)>(p);
        \\    __builtin_nontemporal_store(v, &vp[idx]);
        \\}
        \\
        \\__device__ __forceinline__ int32_t kir_ir_dot4_i8(uint32_t a, uint32_t b, int32_t acc) {
        \\    return hix2_kir::kir_dot4_i8(a, b, acc);
        \\}
        \\
        \\__device__ __forceinline__ float kir_ir_dot2_f16(uint32_t a, uint32_t b, float acc) {
        \\    const float a0 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(a & 0xFFFFu));
        \\    const float a1 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(a >> 16));
        \\    const float b0 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(b & 0xFFFFu));
        \\    const float b1 = hix2_kir::f16_bits_to_f32(static_cast<uint16_t>(b >> 16));
        \\    return fmaf(a1, b1, fmaf(a0, b0, acc));
        \\}
        \\
        \\__device__ __forceinline__ uint32_t kir_ir_bfe_u32(uint32_t val, uint32_t offset, uint32_t bits) {
        \\    if (bits == 0u || offset >= 32u) return 0u;
        \\    const uint32_t shifted = val >> offset;
        \\    if (bits >= 32u) return shifted;
        \\    return shifted & ((1u << bits) - 1u);
        \\}
        \\
        \\__device__ __forceinline__ int32_t kir_ir_bfe_i32(int32_t val, uint32_t offset, uint32_t bits) {
        \\    if (bits == 0u || offset >= 32u) return 0;
        \\    const uint32_t rem = 32u - offset;
        \\    const uint32_t w = (bits > rem) ? rem : bits;
        \\    const uint32_t sh = 32u - w;
        \\    return static_cast<int32_t>((static_cast<uint32_t>(val) >> offset) << sh) >> sh;
        \\}
        \\
        \\__device__ __forceinline__ uint32_t kir_ir_byte_perm_lane(uint32_t a, uint32_t b, uint32_t sel) {
        \\    const uint32_t s = sel & 0xFFu;
        \\    if (s < 4u) return (b >> (s * 8u)) & 0xFFu;
        \\    if (s < 8u) return (a >> ((s - 4u) * 8u)) & 0xFFu;
        \\    if (s == 8u) return (b & 0x00008000u) ? 0xFFu : 0x00u;
        \\    if (s == 9u) return (b & 0x80000000u) ? 0xFFu : 0x00u;
        \\    if (s == 10u) return (a & 0x00008000u) ? 0xFFu : 0x00u;
        \\    if (s == 11u) return (a & 0x80000000u) ? 0xFFu : 0x00u;
        \\    if (s == 12u) return 0x00u;
        \\    return 0xFFu;
        \\}
        \\
        \\__device__ __forceinline__ uint32_t kir_ir_byte_perm(uint32_t a, uint32_t b, uint32_t sel) {
        \\    const uint32_t r0 = kir_ir_byte_perm_lane(a, b, sel >> 0);
        \\    const uint32_t r1 = kir_ir_byte_perm_lane(a, b, sel >> 8);
        \\    const uint32_t r2 = kir_ir_byte_perm_lane(a, b, sel >> 16);
        \\    const uint32_t r3 = kir_ir_byte_perm_lane(a, b, sel >> 24);
        \\    return r0 | (r1 << 8) | (r2 << 16) | (r3 << 24);
        \\}
        \\
        \\__device__ __forceinline__ uint32_t kir_ir_atomic_add_u32_g(G_PTR(uint32_t) p, uint32_t idx, uint32_t v) {
        \\    return atomicAdd(reinterpret_cast<unsigned int*>(p + idx), static_cast<unsigned int>(v));
        \\}
        \\__device__ __forceinline__ int32_t kir_ir_atomic_add_i32_g(G_PTR(int32_t) p, uint32_t idx, int32_t v) {
        \\    return atomicAdd(reinterpret_cast<int*>(p + idx), static_cast<int>(v));
        \\}
        \\__device__ __forceinline__ uint32_t kir_ir_atomic_min_u32_g(G_PTR(uint32_t) p, uint32_t idx, uint32_t v) {
        \\    return atomicMin(reinterpret_cast<unsigned int*>(p + idx), static_cast<unsigned int>(v));
        \\}
        \\__device__ __forceinline__ int32_t kir_ir_atomic_min_i32_g(G_PTR(int32_t) p, uint32_t idx, int32_t v) {
        \\    return atomicMin(reinterpret_cast<int*>(p + idx), static_cast<int>(v));
        \\}
        \\__device__ __forceinline__ uint32_t kir_ir_atomic_max_u32_g(G_PTR(uint32_t) p, uint32_t idx, uint32_t v) {
        \\    return atomicMax(reinterpret_cast<unsigned int*>(p + idx), static_cast<unsigned int>(v));
        \\}
        \\__device__ __forceinline__ int32_t kir_ir_atomic_max_i32_g(G_PTR(int32_t) p, uint32_t idx, int32_t v) {
        \\    return atomicMax(reinterpret_cast<int*>(p + idx), static_cast<int>(v));
        \\}
        \\
        \\template <uint32_t N>
        \\__device__ __forceinline__ uint32_t kir_ir_atomic_add_u32_lds(uint32_t (&arr)[N], uint32_t idx, uint32_t v) {
        \\    return (idx < N) ? atomicAdd(reinterpret_cast<unsigned int*>(&arr[idx]), static_cast<unsigned int>(v)) : 0u;
        \\}
        \\template <uint32_t N>
        \\__device__ __forceinline__ int32_t kir_ir_atomic_add_i32_lds(int32_t (&arr)[N], uint32_t idx, int32_t v) {
        \\    return (idx < N) ? atomicAdd(reinterpret_cast<int*>(&arr[idx]), static_cast<int>(v)) : 0;
        \\}
        \\template <uint32_t N>
        \\__device__ __forceinline__ uint32_t kir_ir_atomic_min_u32_lds(uint32_t (&arr)[N], uint32_t idx, uint32_t v) {
        \\    return (idx < N) ? atomicMin(reinterpret_cast<unsigned int*>(&arr[idx]), static_cast<unsigned int>(v)) : 0u;
        \\}
        \\template <uint32_t N>
        \\__device__ __forceinline__ int32_t kir_ir_atomic_min_i32_lds(int32_t (&arr)[N], uint32_t idx, int32_t v) {
        \\    return (idx < N) ? atomicMin(reinterpret_cast<int*>(&arr[idx]), static_cast<int>(v)) : 0;
        \\}
        \\template <uint32_t N>
        \\__device__ __forceinline__ uint32_t kir_ir_atomic_max_u32_lds(uint32_t (&arr)[N], uint32_t idx, uint32_t v) {
        \\    return (idx < N) ? atomicMax(reinterpret_cast<unsigned int*>(&arr[idx]), static_cast<unsigned int>(v)) : 0u;
        \\}
        \\template <uint32_t N>
        \\__device__ __forceinline__ int32_t kir_ir_atomic_max_i32_lds(int32_t (&arr)[N], uint32_t idx, int32_t v) {
        \\    return (idx < N) ? atomicMax(reinterpret_cast<int*>(&arr[idx]), static_cast<int>(v)) : 0;
        \\}
        \\
        \\__device__ __forceinline__ bool kir_ir_tile_in_bounds(uint32_t count, uint32_t off, uint32_t stride) {
        \\    return stride >= 16u && count >= 16u && off <= count - 16u && ((count - 16u - off) / stride) >= 15u;
        \\}
        \\
        \\__device__ __forceinline__ void kir_ir_wmma_16x16_f16(
        \\    const uint16_t* a_lds, uint32_t a_count, uint32_t a_off, uint32_t a_stride,
        \\    const uint16_t* b_lds, uint32_t b_count, uint32_t b_off, uint32_t b_stride,
        \\    const float* c_lds, uint32_t c_count, uint32_t c_off, uint32_t c_stride,
        \\    float* out_lds, uint32_t out_count, uint32_t out_off, uint32_t out_stride) {
        \\    if (!kir_ir_tile_in_bounds(a_count, a_off, a_stride) ||
        \\        !kir_ir_tile_in_bounds(b_count, b_off, b_stride) ||
        \\        !kir_ir_tile_in_bounds(c_count, c_off, c_stride) ||
        \\        !kir_ir_tile_in_bounds(out_count, out_off, out_stride)) {
        \\        return;
        \\    }
        \\    const uint32_t lane = kir_ir_linear_tid() & 31u;
        \\    float acc[8];
        \\    for (uint32_t e = 0u; e < 8u; ++e) {
        \\        const uint32_t flat = lane * 8u + e;
        \\        const uint32_t m = flat >> 4;
        \\        const uint32_t n = flat & 15u;
        \\        float sum = c_lds[c_off + m * c_stride + n];
        \\        for (uint32_t k = 0u; k < 16u; ++k) {
        \\            const float av = hix2_kir::f16_bits_to_f32(a_lds[a_off + m * a_stride + k]);
        \\            const float bv = hix2_kir::f16_bits_to_f32(b_lds[b_off + k * b_stride + n]);
        \\            sum = fmaf(av, bv, sum);
        \\        }
        \\        acc[e] = sum;
        \\    }
        \\    __syncthreads();
        \\    for (uint32_t e = 0u; e < 8u; ++e) {
        \\        const uint32_t flat = lane * 8u + e;
        \\        const uint32_t m = flat >> 4;
        \\        const uint32_t n = flat & 15u;
        \\        out_lds[out_off + m * out_stride + n] = acc[e];
        \\    }
        \\}
        \\
        \\__device__ __forceinline__ void kir_ir_fwht_128(float* lds, uint32_t lds_count, uint32_t off) {
        \\    if (lds_count < 128u || off > lds_count - 128u) return;
        \\    const uint32_t lane = kir_ir_linear_tid() & 31u;
        \\    const uint32_t base = off + lane * 4u;
        \\    float x0 = lds[base + 0u];
        \\    float x1 = lds[base + 1u];
        \\    float x2 = lds[base + 2u];
        \\    float x3 = lds[base + 3u];
        \\    float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
        \\    x0 = a0 + a2; x1 = a1 + a3; x2 = a0 - a2; x3 = a1 - a3;
        \\    for (uint32_t s = 0u; s < 5u; ++s) {
        \\        const float sign = ((lane >> s) & 1u) ? -1.0f : 1.0f;
        \\        float p0, p1, p2, p3;
        \\        switch (s) {
        \\            case 0u: p0 = hix2_kir::shfl_xor_f32<1>(x0); p1 = hix2_kir::shfl_xor_f32<1>(x1); p2 = hix2_kir::shfl_xor_f32<1>(x2); p3 = hix2_kir::shfl_xor_f32<1>(x3); break;
        \\            case 1u: p0 = hix2_kir::shfl_xor_f32<2>(x0); p1 = hix2_kir::shfl_xor_f32<2>(x1); p2 = hix2_kir::shfl_xor_f32<2>(x2); p3 = hix2_kir::shfl_xor_f32<2>(x3); break;
        \\            case 2u: p0 = hix2_kir::shfl_xor_f32<4>(x0); p1 = hix2_kir::shfl_xor_f32<4>(x1); p2 = hix2_kir::shfl_xor_f32<4>(x2); p3 = hix2_kir::shfl_xor_f32<4>(x3); break;
        \\            case 3u: p0 = hix2_kir::shfl_xor_f32<8>(x0); p1 = hix2_kir::shfl_xor_f32<8>(x1); p2 = hix2_kir::shfl_xor_f32<8>(x2); p3 = hix2_kir::shfl_xor_f32<8>(x3); break;
        \\            default: p0 = hix2_kir::shfl_xor_f32<16>(x0); p1 = hix2_kir::shfl_xor_f32<16>(x1); p2 = hix2_kir::shfl_xor_f32<16>(x2); p3 = hix2_kir::shfl_xor_f32<16>(x3); break;
        \\        }
        \\        x0 = p0 + sign * x0;
        \\        x1 = p1 + sign * x1;
        \\        x2 = p2 + sign * x2;
        \\        x3 = p3 + sign * x3;
        \\    }
        \\    lds[base + 0u] = x0;
        \\    lds[base + 1u] = x1;
        \\    lds[base + 2u] = x2;
        \\    lds[base + 3u] = x3;
        \\}
        \\
    );
}

fn isConstInBounds(k: *const ast.Kernel, idx: ast.ExprId, count: u32) bool {
    return switch (k.exprs[idx]) {
        .const_u32 => |v| v < count,
        .const_i32 => |v| v >= 0 and @as(u32, @intCast(v)) < count,
        else => false,
    };
}

pub fn emitPreamble(buf: *std.ArrayList(u8), allocator: std.mem.Allocator) !void {
    try buf.appendSlice(allocator,
        \\#pragma once
        \\// GENERATED BY tools/kir/ir/emit_hip.zig — DO NOT EDIT.
        \\// Wave32 HIP lowering targeting hix2_kir_{math,reduce,norm,sched}.h + kTargetArch.
        \\#include "hix2_kir_math.h"
        \\#include "hix2_kir_mma.h"
        \\#include "hix2_kir_reduce.h"
        \\#include "hix2_kir_norm.h"
        \\#include "hix2_kir_sched.h"
        \\
        \\namespace hix2_kir_ir {
        \\
        \\static_assert(hix2_kir::kTargetArch.wave_size == 32, "KIR micro-IR requires Wave32 targets");
        \\
        \\__device__ __forceinline__ uint32_t kir_ir_linear_tid() {
        \\    return static_cast<uint32_t>(threadIdx.x) +
        \\           static_cast<uint32_t>(blockDim.x) *
        \\               (static_cast<uint32_t>(threadIdx.y) +
        \\                static_cast<uint32_t>(blockDim.y) * static_cast<uint32_t>(threadIdx.z));
        \\}
        \\
        \\template <typename T, uint32_t N>
        \\__device__ __forceinline__ T kir_ir_load_lds(const T (&arr)[N], uint32_t idx, T zero_val) {
        \\    return (idx < N) ? arr[idx] : zero_val;
        \\}
        \\
        \\template <typename T>
        \\__device__ __forceinline__ T kir_ir_load_global_cached(G_CPTR(T) p, uint32_t idx) {
        \\    return p[idx];
        \\}
        \\
        \\template <typename T>
        \\__device__ __forceinline__ T kir_ir_load_global_nt(G_CPTR(T) p, uint32_t idx) {
        \\    if constexpr (hix2_kir::kTargetArch.has_mall()) {
        \\        return __builtin_nontemporal_load(&p[idx]);
        \\    }
        \\    return p[idx];
        \\}
        \\
        \\template <typename T>
        \\__device__ __forceinline__ T kir_ir_load_global_dlc(G_CPTR(T) p, uint32_t idx) {
        \\    if constexpr (hix2_kir::kTargetArch.l3_infinity_cache_mb > 0) {
        \\        return __builtin_nontemporal_load(&p[idx]);
        \\    }
        \\    return p[idx];
        \\}
        \\
    );
    try emitSharedWaveK1Helpers(buf, allocator);
    try buf.appendSlice(allocator,
        \\} // namespace hix2_kir_ir
        \\
        \\
    );
}

fn emitLoadGlobal(
    k: *const ast.Kernel,
    pid: ast.ParamId,
    index: ast.ExprId,
    policy: ast.CachePolicy,
    buf: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
) !void {
    const p = k.params[pid];
    const fn_name = switch (policy) {
        .cached => "hix2_kir_ir::kir_ir_load_global_cached",
        .nontemporal => "hix2_kir_ir::kir_ir_load_global_nt",
        .dlc => "hix2_kir_ir::kir_ir_load_global_dlc",
    };
    if (p.dtype == .f16) {
        try buf.appendSlice(allocator, "hix2_kir::f16_bits_to_f32(");
        try appendFmt(buf, allocator, "{s}<uint16_t>({s}, static_cast<uint32_t>(", .{ fn_name, p.name });
        try emitExpr(k, index, buf, allocator);
        try buf.appendSlice(allocator, ")))");
    } else {
        try appendFmt(buf, allocator, "{s}<{s}>({s}, static_cast<uint32_t>(", .{ fn_name, storageCppType(p.dtype), p.name });
        try emitExpr(k, index, buf, allocator);
        try buf.appendSlice(allocator, "))");
    }
}

fn emitStoreGlobal(
    k: *const ast.Kernel,
    pid: ast.ParamId,
    index: ast.ExprId,
    value: ast.ExprId,
    policy: ast.CachePolicy,
    buf: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
) !void {
    const p = k.params[pid];
    const is_nt = (policy == .nontemporal or policy == .dlc);
    if (p.dtype == .f16) {
        if (is_nt) {
            try appendFmt(buf, allocator, "hix2_kir::store_nt_u16(&{s}[static_cast<uint32_t>(", .{p.name});
            try emitExpr(k, index, buf, allocator);
            try buf.appendSlice(allocator, ")], hix2_kir::f32_to_f16_bits_rn(");
            try emitExpr(k, value, buf, allocator);
            try buf.appendSlice(allocator, "));\n");
        } else {
            try appendFmt(buf, allocator, "{s}[static_cast<uint32_t>(", .{p.name});
            try emitExpr(k, index, buf, allocator);
            try buf.appendSlice(allocator, ")] = hix2_kir::f32_to_f16_bits_rn(");
            try emitExpr(k, value, buf, allocator);
            try buf.appendSlice(allocator, ");\n");
        }
    } else if (p.dtype == .f32 and is_nt) {
        try appendFmt(buf, allocator, "hix2_kir::store_nt_f32(&{s}[static_cast<uint32_t>(", .{p.name});
        try emitExpr(k, index, buf, allocator);
        try buf.appendSlice(allocator, ")], ");
        try emitExpr(k, value, buf, allocator);
        try buf.appendSlice(allocator, ");\n");
    } else {
        try appendFmt(buf, allocator, "{s}[static_cast<uint32_t>(", .{p.name});
        try emitExpr(k, index, buf, allocator);
        try buf.appendSlice(allocator, ")] = ");
        try emitExpr(k, value, buf, allocator);
        try buf.appendSlice(allocator, ";\n");
    }
}

fn emitExpr(k: *const ast.Kernel, id: ast.ExprId, buf: *std.ArrayList(u8), allocator: std.mem.Allocator) ast.ValidationError!void {
    const e = k.exprs[id];
    switch (e) {
        .param => |pid| {
            const p = k.params[pid];
            if (p.dtype == .f16) {
                try appendFmt(buf, allocator, "hix2_kir::f16_bits_to_f32({s})", .{p.name});
            } else {
                try buf.appendSlice(allocator, p.name);
            }
        },
        .const_f32 => |v| try appendFloatLit(buf, allocator, v),
        .const_u32 => |v| try appendFmt(buf, allocator, "{d}u", .{v}),
        .const_i32 => |v| try appendFmt(buf, allocator, "({d})", .{v}),
        .const_bool => |v| try buf.appendSlice(allocator, if (v) "true" else "false"),
        .var_ref => |vid| try buf.appendSlice(allocator, k.vars[vid].name),
        .tid => |d| try appendFmt(buf, allocator, "static_cast<uint32_t>(threadIdx.{s})", .{d.suffix()}),
        .lane_id => try buf.appendSlice(allocator, "(hix2_kir_ir::kir_ir_linear_tid() & 31u)"),
        .wave_id => try buf.appendSlice(allocator, "(hix2_kir_ir::kir_ir_linear_tid() >> 5)"),
        .block_id => |d| try appendFmt(buf, allocator, "static_cast<uint32_t>(blockIdx.{s})", .{d.suffix()}),
        .load_global => |lg| try emitLoadGlobal(k, lg.param, lg.index, lg.cache_policy, buf, allocator),
        .load_global_vec4 => |lg| {
            const p = k.params[lg.param];
            const fn_name = switch (lg.cache_policy) {
                .cached => "hix2_kir_ir::kir_ir_load_vec4_cached",
                .nontemporal => "hix2_kir_ir::kir_ir_load_vec4_nt",
                .dlc => "hix2_kir_ir::kir_ir_load_vec4_dlc",
            };
            const vec_ty = if (p.dtype == .f32) "float4" else "uint4";
            try appendFmt(buf, allocator, "{s}<{s}, {s}>({s}, static_cast<uint32_t>(", .{ fn_name, vec_ty, storageCppType(p.dtype), p.name });
            try emitExpr(k, lg.index, buf, allocator);
            try buf.appendSlice(allocator, "))");
        },
        .vec4_extract => |ve| {
            try buf.append(allocator, '(');
            try emitExpr(k, ve.value, buf, allocator);
            try appendFmt(buf, allocator, ").{s}", .{vec4LaneSuffix(ve.lane)});
        },
        .vec4_pack => |vp| {
            const ty = try k.exprType(vp.x);
            const maker = if (ty == .f32) "make_float4" else "make_uint4";
            try appendFmt(buf, allocator, "{s}(", .{maker});
            try emitExpr(k, vp.x, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, vp.y, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, vp.z, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, vp.w, buf, allocator);
            try buf.append(allocator, ')');
        },
        .atomic_global => |ag| {
            const p = k.params[ag.param];
            const ty_suf = if (p.dtype == .i32) "i32" else "u32";
            const op_name = @tagName(ag.op);
            try appendFmt(buf, allocator, "hix2_kir_ir::kir_ir_atomic_{s}_{s}_g({s}, static_cast<uint32_t>(", .{ op_name, ty_suf, p.name });
            try emitExpr(k, ag.index, buf, allocator);
            try buf.appendSlice(allocator, "), ");
            try emitExpr(k, ag.value, buf, allocator);
            try buf.append(allocator, ')');
        },
        .atomic_lds => |al| {
            const d = k.lds[al.lds];
            const ty_suf = if (d.dtype == .i32) "i32" else "u32";
            const op_name = @tagName(al.op);
            try appendFmt(buf, allocator, "hix2_kir_ir::kir_ir_atomic_{s}_{s}_lds({s}, static_cast<uint32_t>(", .{ op_name, ty_suf, d.name });
            try emitExpr(k, al.index, buf, allocator);
            try buf.appendSlice(allocator, "), ");
            try emitExpr(k, al.value, buf, allocator);
            try buf.append(allocator, ')');
        },
        .dot4_i8 => |d4| {
            try buf.appendSlice(allocator, "hix2_kir_ir::kir_ir_dot4_i8(");
            try emitExpr(k, d4.a, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, d4.b, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, d4.acc, buf, allocator);
            try buf.append(allocator, ')');
        },
        .dot2_f16 => |d2| {
            try buf.appendSlice(allocator, "hix2_kir_ir::kir_ir_dot2_f16(");
            try emitExpr(k, d2.a, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, d2.b, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, d2.acc, buf, allocator);
            try buf.append(allocator, ')');
        },
        .bfe_u32 => |b| {
            try buf.appendSlice(allocator, "hix2_kir_ir::kir_ir_bfe_u32(");
            try emitExpr(k, b.value, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, b.offset, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, b.bits, buf, allocator);
            try buf.append(allocator, ')');
        },
        .bfe_i32 => |b| {
            try buf.appendSlice(allocator, "hix2_kir_ir::kir_ir_bfe_i32(");
            try emitExpr(k, b.value, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, b.offset, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, b.bits, buf, allocator);
            try buf.append(allocator, ')');
        },
        .byte_perm => |bp| {
            try buf.appendSlice(allocator, "hix2_kir_ir::kir_ir_byte_perm(");
            try emitExpr(k, bp.a, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, bp.b, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, bp.sel, buf, allocator);
            try buf.append(allocator, ')');
        },
        .load_lds => |ll| {
            const d = k.lds[ll.lds];
            const safe = !isConstInBounds(k, ll.index, d.count);
            if (d.dtype == .f16) {
                try buf.appendSlice(allocator, "hix2_kir::f16_bits_to_f32(");
                if (safe) {
                    try appendFmt(buf, allocator, "hix2_kir_ir::kir_ir_load_lds({s}, static_cast<uint32_t>(", .{d.name});
                    try emitExpr(k, ll.index, buf, allocator);
                    try buf.appendSlice(allocator, "), static_cast<uint16_t>(0u))");
                } else {
                    try appendFmt(buf, allocator, "{s}[static_cast<uint32_t>(", .{d.name});
                    try emitExpr(k, ll.index, buf, allocator);
                    try buf.appendSlice(allocator, ")]");
                }
                try buf.append(allocator, ')');
            } else if (safe) {
                const zero = switch (d.dtype.computeType()) {
                    .f32 => "0.0f",
                    .u32 => "0u",
                    .i32 => "0",
                    .bool => "false",
                    .f16, .vec4_u32, .vec4_f32 => unreachable,
                };
                try appendFmt(buf, allocator, "hix2_kir_ir::kir_ir_load_lds({s}, static_cast<uint32_t>(", .{d.name});
                try emitExpr(k, ll.index, buf, allocator);
                try appendFmt(buf, allocator, "), {s})", .{zero});
            } else {
                try appendFmt(buf, allocator, "{s}[static_cast<uint32_t>(", .{d.name});
                try emitExpr(k, ll.index, buf, allocator);
                try buf.appendSlice(allocator, ")]");
            }
        },
        .wave_sum => |inner| {
            try buf.appendSlice(allocator, "hix2_kir::wave_sum_f32(");
            try emitExpr(k, inner, buf, allocator);
            try buf.append(allocator, ')');
        },
        .wave_max => |inner| {
            try buf.appendSlice(allocator, "hix2_kir::wave_max_f32(");
            try emitExpr(k, inner, buf, allocator);
            try buf.append(allocator, ')');
        },
        .lane_shuffle_xor => |sh| {
            const ty = try k.exprType(sh.value);
            const fn_name = switch (ty) {
                .f32 => "hix2_kir::shfl_xor_f32",
                .u32 => "hix2_kir::shfl_xor_u32",
                .i32 => "hix2_kir::shfl_xor_i32",
                else => return error.TypeMismatch,
            };
            try appendFmt(buf, allocator, "{s}<{d}>(", .{ fn_name, sh.mask });
            try emitExpr(k, sh.value, buf, allocator);
            try buf.append(allocator, ')');
        },
        .fma => |f| {
            try buf.appendSlice(allocator, "fmaf(");
            try emitExpr(k, f.a, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, f.b, buf, allocator);
            try buf.appendSlice(allocator, ", ");
            try emitExpr(k, f.c, buf, allocator);
            try buf.append(allocator, ')');
        },
        .rsqrt => |inner| {
            try buf.appendSlice(allocator, "rsqrtf(");
            try emitExpr(k, inner, buf, allocator);
            try buf.append(allocator, ')');
        },
        .exp => |inner| {
            try buf.appendSlice(allocator, "hw_exp2_f32((");
            try emitExpr(k, inner, buf, allocator);
            try buf.appendSlice(allocator, ") * hix2_kir::kLog2e)");
        },
        .silu => |inner| {
            try buf.appendSlice(allocator, "hix2_kir::silu_f32(");
            try emitExpr(k, inner, buf, allocator);
            try buf.append(allocator, ')');
        },
        .sigmoid => |inner| {
            try buf.appendSlice(allocator, "hix2_kir::sigmoid_f32(");
            try emitExpr(k, inner, buf, allocator);
            try buf.append(allocator, ')');
        },
        .tanh => |inner| {
            try buf.appendSlice(allocator, "tanhf(");
            try emitExpr(k, inner, buf, allocator);
            try buf.append(allocator, ')');
        },
        .cos => |inner| {
            try buf.appendSlice(allocator, "cosf(");
            try emitExpr(k, inner, buf, allocator);
            try buf.append(allocator, ')');
        },
        .sin => |inner| {
            try buf.appendSlice(allocator, "sinf(");
            try emitExpr(k, inner, buf, allocator);
            try buf.append(allocator, ')');
        },
        .neg => |inner| {
            try buf.appendSlice(allocator, "(-(");
            try emitExpr(k, inner, buf, allocator);
            try buf.appendSlice(allocator, "))");
        },
        .cast => |c| {
            if (c.dtype == .f16) {
                try buf.appendSlice(allocator, "hix2_kir::f16_bits_to_f32(hix2_kir::f32_to_f16_bits_rn(");
                try emitExpr(k, c.value, buf, allocator);
                try buf.appendSlice(allocator, "))");
            } else {
                try appendFmt(buf, allocator, "static_cast<{s}>(", .{computeCppType(c.dtype)});
                try emitExpr(k, c.value, buf, allocator);
                try buf.append(allocator, ')');
            }
        },
        .bin => |b| {
            try buf.append(allocator, '(');
            try emitExpr(k, b.lhs, buf, allocator);
            try appendFmt(buf, allocator, " {s} ", .{b.op.symbol()});
            try emitExpr(k, b.rhs, buf, allocator);
            try buf.append(allocator, ')');
        },
    }
}

fn emitStmts(k: *const ast.Kernel, stmts: []const ast.StmtId, depth: usize, buf: *std.ArrayList(u8), allocator: std.mem.Allocator) ast.ValidationError!void {
    for (stmts) |sid| {
        const st = k.stmts[sid];
        switch (st) {
            .decl_var => |dv| {
                const v = k.vars[dv.var_id];
                try appendIndent(buf, allocator, depth);
                if (!v.is_mut) try buf.appendSlice(allocator, "const ");
                try appendFmt(buf, allocator, "{s} {s} = ", .{ computeCppType(v.dtype), v.name });
                try emitExpr(k, dv.init, buf, allocator);
                try buf.appendSlice(allocator, ";\n");
            },
            .assign => |asg| {
                const v = k.vars[asg.var_id];
                try appendIndent(buf, allocator, depth);
                try appendFmt(buf, allocator, "{s} = ", .{v.name});
                try emitExpr(k, asg.value, buf, allocator);
                try buf.appendSlice(allocator, ";\n");
            },
            .store_global => |sg| {
                try appendIndent(buf, allocator, depth);
                try emitStoreGlobal(k, sg.param, sg.index, sg.value, sg.cache_policy, buf, allocator);
            },
            .store_global_vec4 => |sg| {
                const p = k.params[sg.param];
                const vec_ty = if (p.dtype == .f32) "float4" else "uint4";
                const fn_name = switch (sg.cache_policy) {
                    .cached => "hix2_kir_ir::kir_ir_store_vec4_cached",
                    .nontemporal, .dlc => "hix2_kir_ir::kir_ir_store_vec4_nt",
                };
                try appendIndent(buf, allocator, depth);
                try appendFmt(buf, allocator, "{s}<{s}, {s}>({s}, static_cast<uint32_t>(", .{ fn_name, vec_ty, storageCppType(p.dtype), p.name });
                try emitExpr(k, sg.index, buf, allocator);
                try buf.appendSlice(allocator, "), ");
                try emitExpr(k, sg.value, buf, allocator);
                try buf.appendSlice(allocator, ");\n");
            },
            .wmma_16x16_f16 => |wm| {
                try appendIndent(buf, allocator, depth);
                try appendFmt(buf, allocator, "hix2_kir_ir::kir_ir_wmma_16x16_f16({s}, {d}u, static_cast<uint32_t>(", .{ k.lds[wm.a_lds].name, k.lds[wm.a_lds].count });
                try emitExpr(k, wm.a_off, buf, allocator);
                try buf.appendSlice(allocator, "), static_cast<uint32_t>(");
                try emitExpr(k, wm.a_stride, buf, allocator);
                try appendFmt(buf, allocator, "), {s}, {d}u, static_cast<uint32_t>(", .{ k.lds[wm.b_lds].name, k.lds[wm.b_lds].count });
                try emitExpr(k, wm.b_off, buf, allocator);
                try buf.appendSlice(allocator, "), static_cast<uint32_t>(");
                try emitExpr(k, wm.b_stride, buf, allocator);
                try appendFmt(buf, allocator, "), {s}, {d}u, static_cast<uint32_t>(", .{ k.lds[wm.c_lds].name, k.lds[wm.c_lds].count });
                try emitExpr(k, wm.c_off, buf, allocator);
                try buf.appendSlice(allocator, "), static_cast<uint32_t>(");
                try emitExpr(k, wm.c_stride, buf, allocator);
                try appendFmt(buf, allocator, "), {s}, {d}u, static_cast<uint32_t>(", .{ k.lds[wm.out_lds].name, k.lds[wm.out_lds].count });
                try emitExpr(k, wm.out_off, buf, allocator);
                try buf.appendSlice(allocator, "), static_cast<uint32_t>(");
                try emitExpr(k, wm.out_stride, buf, allocator);
                try buf.appendSlice(allocator, "));\n");
            },
            .fwht_128 => |fw| {
                try appendIndent(buf, allocator, depth);
                try appendFmt(buf, allocator, "hix2_kir_ir::kir_ir_fwht_128({s}, {d}u, static_cast<uint32_t>(", .{ k.lds[fw.lds].name, k.lds[fw.lds].count });
                try emitExpr(k, fw.offset, buf, allocator);
                try buf.appendSlice(allocator, "));\n");
            },
            .store_lds => |sl| {
                const d = k.lds[sl.lds];
                const safe = !isConstInBounds(k, sl.index, d.count);
                try appendIndent(buf, allocator, depth);
                if (safe) {
                    try appendFmt(buf, allocator, "const uint32_t kir_lds_idx_{d} = static_cast<uint32_t>(", .{sid});
                    try emitExpr(k, sl.index, buf, allocator);
                    try buf.appendSlice(allocator, ");\n");
                    try appendIndent(buf, allocator, depth);
                    try appendFmt(buf, allocator, "if (kir_lds_idx_{d} < {d}u) {{ {s}[kir_lds_idx_{d}] = ", .{ sid, d.count, d.name, sid });
                } else {
                    try appendFmt(buf, allocator, "{s}[static_cast<uint32_t>(", .{d.name});
                    try emitExpr(k, sl.index, buf, allocator);
                    try buf.appendSlice(allocator, ")] = ");
                }
                if (d.dtype == .f16) {
                    try buf.appendSlice(allocator, "hix2_kir::f32_to_f16_bits_rn(");
                    try emitExpr(k, sl.value, buf, allocator);
                    try buf.appendSlice(allocator, ");");
                } else {
                    try emitExpr(k, sl.value, buf, allocator);
                    try buf.appendSlice(allocator, ";");
                }
                if (safe) {
                    try buf.appendSlice(allocator, " }");
                }
                try buf.append(allocator, '\n');
            },
            .barrier => {
                try appendIndent(buf, allocator, depth);
                try buf.appendSlice(allocator, "__syncthreads();\n");
            },
            .loop => |lp| {
                const iv = k.vars[lp.iter_var];
                try appendIndent(buf, allocator, depth);
                try appendFmt(buf, allocator, "const {s} kir_stop_{d} = ", .{ computeCppType(iv.dtype), sid });
                try emitExpr(k, lp.stop, buf, allocator);
                try buf.appendSlice(allocator, ";\n");
                try appendIndent(buf, allocator, depth);
                try appendFmt(buf, allocator, "const {s} kir_step_{d} = ", .{ computeCppType(iv.dtype), sid });
                try emitExpr(k, lp.step, buf, allocator);
                try buf.appendSlice(allocator, ";\n");
                try appendIndent(buf, allocator, depth);
                try appendFmt(buf, allocator, "for ({s} {s} = ", .{ computeCppType(iv.dtype), iv.name });
                try emitExpr(k, lp.start, buf, allocator);
                try appendFmt(buf, allocator, "; {s} < kir_stop_{d}; ) {{\n", .{ iv.name, sid });
                try emitStmts(k, lp.body, depth + 1, buf, allocator);
                try appendIndent(buf, allocator, depth + 1);
                try appendFmt(
                    buf,
                    allocator,
                    "if ((static_cast<uint32_t>(kir_stop_{d}) - static_cast<uint32_t>({s})) <= static_cast<uint32_t>(kir_step_{d})) {{ break; }}\n",
                    .{ sid, iv.name, sid },
                );
                try appendIndent(buf, allocator, depth + 1);
                try appendFmt(buf, allocator, "{s} += kir_step_{d};\n", .{ iv.name, sid });
                try appendIndent(buf, allocator, depth);
                try buf.appendSlice(allocator, "}\n");
            },
            .if_stmt => |ifs| {
                try appendIndent(buf, allocator, depth);
                try buf.appendSlice(allocator, "if ");
                if (k.exprs[ifs.cond] != .bin) try buf.append(allocator, '(');
                try emitExpr(k, ifs.cond, buf, allocator);
                if (k.exprs[ifs.cond] != .bin) try buf.append(allocator, ')');
                try buf.appendSlice(allocator, " {\n");
                try emitStmts(k, ifs.then_body, depth + 1, buf, allocator);
                if (ifs.else_body.len > 0) {
                    try appendIndent(buf, allocator, depth);
                    try buf.appendSlice(allocator, "} else {\n");
                    try emitStmts(k, ifs.else_body, depth + 1, buf, allocator);
                }
                try appendIndent(buf, allocator, depth);
                try buf.appendSlice(allocator, "}\n");
            },
        }
    }
}

pub fn emitKernel(k: *const ast.Kernel, buf: *std.ArrayList(u8), allocator: std.mem.Allocator) !void {
    try k.validate();
    try appendFmt(buf, allocator,
        \\static_assert({d} >= hix2_kir::kWaveSize && {d} <= 1024 && ({d} % hix2_kir::kWaveSize) == 0,
        \\              "{s}: BlockThreads must be a Wave32 multiple");
        \\static_assert({d} <= hix2_kir::kTargetArch.lds_per_cu_bytes,
        \\              "{s}: LDS exceeds kTargetArch budget");
        \\
        \\extern "C" __global__ __launch_bounds__({d})
        \\void {s}(
        \\
    , .{
        k.block_threads,
        k.block_threads,
        k.block_threads,
        k.name,
        k.ldsBytes(),
        k.name,
        k.block_threads,
        k.name,
    });

    for (k.params, 0..) |p, idx| {
        const comma = if (idx + 1 < k.params.len) "," else "";
        switch (p.kind) {
            .scalar => try appendFmt(buf, allocator, "    {s} {s}{s}\n", .{ storageCppType(p.dtype), p.name, comma }),
            .ptr_const => try appendFmt(buf, allocator, "    G_CPTR({s}) __restrict__ {s}{s}\n", .{ storageCppType(p.dtype), p.name, comma }),
            .ptr_mut => try appendFmt(buf, allocator, "    G_PTR({s}) __restrict__ {s}{s}\n", .{ storageCppType(p.dtype), p.name, comma }),
        }
    }
    try buf.appendSlice(allocator, ") {\n");

    for (k.lds) |d| {
        if (d.align_bytes > 0) {
            try appendFmt(buf, allocator, "    __align__({d}) __shared__ {s} {s}[{d}];\n", .{ d.align_bytes, storageCppType(d.dtype), d.name, d.count });
        } else {
            try appendFmt(buf, allocator, "    __shared__ {s} {s}[{d}];\n", .{ storageCppType(d.dtype), d.name, d.count });
        }
    }
    for (k.params, 0..) |_, idx| {
        if (!k.isParamUsed(@intCast(idx))) {
            try appendFmt(buf, allocator, "    (void){s};\n", .{k.params[idx].name});
        }
    }

    try emitStmts(k, k.body, 1, buf, allocator);
    try buf.appendSlice(allocator, "}\n\n");
}

/// Standalone Wave32 target parameters mirroring `tools/kir/targets.zig` so
/// `tools/kir/ir/` stays self-contained without cross-directory imports.
pub const TargetArch = struct {
    name: []const u8,
    wave_size: u32 = 32,
    lds_per_cu_bytes: u32 = 65536,
    l3_infinity_cache_mb: u32,
    has_dot4_i8: bool = true,
    has_dot2_f16: bool = true,
    has_wmma_f16: bool = false,

    pub fn hasMall(self: TargetArch) bool {
        return self.l3_infinity_cache_mb > 0;
    }

    pub const gfx1010: TargetArch = .{ .name = "gfx1010", .l3_infinity_cache_mb = 0, .has_dot4_i8 = false, .has_dot2_f16 = false, .has_wmma_f16 = false };
    pub const gfx1011: TargetArch = .{ .name = "gfx1011", .l3_infinity_cache_mb = 0, .has_dot4_i8 = true, .has_dot2_f16 = true, .has_wmma_f16 = false };
    pub const gfx1012: TargetArch = .{ .name = "gfx1012", .l3_infinity_cache_mb = 0, .has_dot4_i8 = true, .has_dot2_f16 = true, .has_wmma_f16 = false };
    pub const gfx1030: TargetArch = .{ .name = "gfx1030", .l3_infinity_cache_mb = 128, .has_dot4_i8 = true, .has_dot2_f16 = true, .has_wmma_f16 = false };
    pub const gfx1031: TargetArch = .{ .name = "gfx1031", .l3_infinity_cache_mb = 96, .has_dot4_i8 = true, .has_dot2_f16 = true, .has_wmma_f16 = false };
    pub const gfx1036: TargetArch = .{ .name = "gfx1036", .l3_infinity_cache_mb = 0, .has_dot4_i8 = true, .has_dot2_f16 = true, .has_wmma_f16 = false };
    pub const gfx1100: TargetArch = .{ .name = "gfx1100", .l3_infinity_cache_mb = 96, .has_dot4_i8 = true, .has_dot2_f16 = true, .has_wmma_f16 = true };
    pub const gfx1101: TargetArch = .{ .name = "gfx1101", .l3_infinity_cache_mb = 64, .has_dot4_i8 = true, .has_dot2_f16 = true, .has_wmma_f16 = true };
    pub const gfx1102: TargetArch = .{ .name = "gfx1102", .l3_infinity_cache_mb = 32, .has_dot4_i8 = true, .has_dot2_f16 = true, .has_wmma_f16 = true };
    pub const gfx1103: TargetArch = .{ .name = "gfx1103", .l3_infinity_cache_mb = 0, .has_dot4_i8 = true, .has_dot2_f16 = true, .has_wmma_f16 = true };
    pub const gfx1150: TargetArch = .{ .name = "gfx1150", .l3_infinity_cache_mb = 0, .has_dot4_i8 = true, .has_dot2_f16 = true, .has_wmma_f16 = true };
    pub const gfx1151: TargetArch = .{ .name = "gfx1151", .l3_infinity_cache_mb = 32, .has_dot4_i8 = true, .has_dot2_f16 = true, .has_wmma_f16 = true };
    pub const gfx1200: TargetArch = .{ .name = "gfx1200", .l3_infinity_cache_mb = 32, .has_dot4_i8 = true, .has_dot2_f16 = true, .has_wmma_f16 = true };
    pub const gfx1201: TargetArch = .{ .name = "gfx1201", .l3_infinity_cache_mb = 64, .has_dot4_i8 = true, .has_dot2_f16 = true, .has_wmma_f16 = true };
};

pub const Options = struct {
    /// When true, emit a fully self-contained C++17/HIP header with minimal
    /// inline Wave32 helper definitions and zero `#include "hix2_kir_*.h"`.
    standalone: bool = false,
    /// Target architecture parameters emitted into standalone `kTargetArch`
    /// so cache-hint behavior (e.g. `has_mall()`) matches the export target.
    target_arch: TargetArch = .gfx1030,
};

pub fn emitStandalonePreamble(buf: *std.ArrayList(u8), allocator: std.mem.Allocator) !void {
    return emitStandalonePreambleForTarget(buf, allocator, .gfx1030);
}

pub fn emitStandalonePreambleForTarget(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, target: TargetArch) !void {
    try appendFmt(buf, allocator,
        \\#pragma once
        \\// GENERATED BY tools/kir/ir/emit_hip.zig (standalone mode, target={s}) — DO NOT EDIT.
        \\// Self-contained Wave32 HIP C++17 export (zero hix2_kir_*.h dependencies).
        \\#include <hip/hip_runtime.h>
        \\#include <cmath>
        \\#include <cstdint>
        \\
        \\#define G_PTR(T) T __attribute__((address_space(1))) *
        \\#define G_CPTR(T) const T __attribute__((address_space(1))) *
        \\
        \\static __device__ __forceinline__ float hw_exp2_f32(float x) {{
        \\    return exp2f(x);
        \\}}
        \\
        \\namespace hix2_kir {{
        \\
        \\inline constexpr uint32_t kWaveSize = 32u;
        \\inline constexpr float kLog2e = 1.44269504088896340736f;
        \\
        \\struct TargetArch {{
        \\    uint32_t wave_size;
        \\    uint32_t lds_per_cu_bytes;
        \\    uint32_t l3_infinity_cache_mb;
        \\    bool has_dot4_i8;
        \\    bool has_dot2_f16;
        \\    bool has_wmma_f16;
        \\    constexpr bool has_mall() const {{ return l3_infinity_cache_mb > 0u; }}
        \\}};
        \\inline constexpr TargetArch kTargetArch{{{d}u, {d}u, {d}u, {}, {}, {}}};
        \\
    , .{ target.name, target.wave_size, target.lds_per_cu_bytes, target.l3_infinity_cache_mb, target.has_dot4_i8, target.has_dot2_f16, target.has_wmma_f16 });
    try buf.appendSlice(allocator,
        \\
        \\__device__ __forceinline__ float f16_bits_to_f32(uint16_t b) {
        \\    return static_cast<float>(__builtin_bit_cast(_Float16, b));
        \\}
        \\
        \\__device__ __forceinline__ uint16_t f32_to_f16_bits_rn(float v) {
        \\    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(v));
        \\}
        \\
        \\__device__ __forceinline__ void store_nt_u16(G_PTR(uint16_t) p, uint16_t v) {
        \\    __builtin_nontemporal_store(v, p);
        \\}
        \\
        \\__device__ __forceinline__ void store_nt_f32(G_PTR(float) p, float v) {
        \\    __builtin_nontemporal_store(v, p);
        \\}
        \\
        \\template <int Mask>
        \\__device__ __forceinline__ int shfl_xor_i32(int v) {
        \\    static_assert(Mask >= 1 && Mask < 32 && ((Mask & (Mask - 1)) == 0), "Mask must be pow2 < 32");
        \\    return __shfl_xor(v, Mask, 32);
        \\}
        \\
        \\template <int Mask>
        \\__device__ __forceinline__ uint32_t shfl_xor_u32(uint32_t v) {
        \\    return static_cast<uint32_t>(shfl_xor_i32<Mask>(static_cast<int>(v)));
        \\}
        \\
        \\template <int Mask>
        \\__device__ __forceinline__ float shfl_xor_f32(float v) {
        \\    return __builtin_bit_cast(float, shfl_xor_i32<Mask>(__builtin_bit_cast(int, v)));
        \\}
        \\
        \\__device__ __forceinline__ float wave_sum_f32(float v) {
        \\    v += shfl_xor_f32<16>(v);
        \\    v += shfl_xor_f32<8>(v);
        \\    v += shfl_xor_f32<4>(v);
        \\    v += shfl_xor_f32<2>(v);
        \\    v += shfl_xor_f32<1>(v);
        \\    return v;
        \\}
        \\
        \\__device__ __forceinline__ float wave_max_f32(float v) {
        \\    v = fmaxf(v, shfl_xor_f32<16>(v));
        \\    v = fmaxf(v, shfl_xor_f32<8>(v));
        \\    v = fmaxf(v, shfl_xor_f32<4>(v));
        \\    v = fmaxf(v, shfl_xor_f32<2>(v));
        \\    v = fmaxf(v, shfl_xor_f32<1>(v));
        \\    return v;
        \\}
        \\
        \\__device__ __forceinline__ float sigmoid_f32(float x) {
        \\    return 1.0f / (1.0f + hw_exp2_f32(-x * kLog2e));
        \\}
        \\
        \\__device__ __forceinline__ int32_t kir_dot4_i8(uint32_t a, uint32_t b, int32_t c) {
        \\    int32_t acc = c;
        \\    #pragma unroll
        \\    for (int i = 0; i < 4; ++i) {
        \\        const int8_t sa = static_cast<int8_t>((a >> (i * 8)) & 0xFFu);
        \\        const int8_t sb = static_cast<int8_t>((b >> (i * 8)) & 0xFFu);
        \\        acc += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
        \\    }
        \\    return acc;
        \\}
        \\
        \\__device__ __forceinline__ float silu_f32(float x) {
        \\    return x * sigmoid_f32(x);
        \\}
        \\
        \\} // namespace hix2_kir
        \\
        \\namespace hix2_kir_ir {
        \\
        \\static_assert(hix2_kir::kTargetArch.wave_size == 32, "KIR micro-IR requires Wave32 targets");
        \\
        \\__device__ __forceinline__ uint32_t kir_ir_linear_tid() {
        \\    return static_cast<uint32_t>(threadIdx.x) +
        \\           static_cast<uint32_t>(blockDim.x) *
        \\               (static_cast<uint32_t>(threadIdx.y) +
        \\                static_cast<uint32_t>(blockDim.y) * static_cast<uint32_t>(threadIdx.z));
        \\}
        \\
        \\template <typename T, uint32_t N>
        \\__device__ __forceinline__ T kir_ir_load_lds(const T (&arr)[N], uint32_t idx, T zero_val) {
        \\    return (idx < N) ? arr[idx] : zero_val;
        \\}
        \\
        \\template <typename T>
        \\__device__ __forceinline__ T kir_ir_load_global_cached(G_CPTR(T) p, uint32_t idx) {
        \\    return p[idx];
        \\}
        \\
        \\template <typename T>
        \\__device__ __forceinline__ T kir_ir_load_global_nt(G_CPTR(T) p, uint32_t idx) {
        \\    if constexpr (hix2_kir::kTargetArch.has_mall()) {
        \\        return __builtin_nontemporal_load(&p[idx]);
        \\    }
        \\    return p[idx];
        \\}
        \\
        \\template <typename T>
        \\__device__ __forceinline__ T kir_ir_load_global_dlc(G_CPTR(T) p, uint32_t idx) {
        \\    if constexpr (hix2_kir::kTargetArch.l3_infinity_cache_mb > 0) {
        \\        return __builtin_nontemporal_load(&p[idx]);
        \\    }
        \\    return p[idx];
        \\}
        \\
    );
    try emitSharedWaveK1Helpers(buf, allocator);
    try buf.appendSlice(allocator,
        \\} // namespace hix2_kir_ir
        \\
        \\
    );
}

pub fn emitModuleWithOptions(kernels: []const ast.Kernel, opts: Options, allocator: std.mem.Allocator) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    if (opts.standalone) {
        try emitStandalonePreambleForTarget(&buf, allocator, opts.target_arch);
    } else {
        try emitPreamble(&buf, allocator);
    }
    for (kernels) |*k| {
        try emitKernel(k, &buf, allocator);
    }
    return try buf.toOwnedSlice(allocator);
}

pub fn emitStandaloneModule(kernels: []const ast.Kernel, allocator: std.mem.Allocator) ![]u8 {
    return emitModuleWithOptions(kernels, .{ .standalone = true }, allocator);
}

pub fn emitModule(kernels: []const ast.Kernel, allocator: std.mem.Allocator) ![]u8 {
    return emitModuleWithOptions(kernels, .{ .standalone = false }, allocator);
}
