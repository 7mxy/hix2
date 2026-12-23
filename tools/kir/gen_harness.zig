//! Standalone HIX2-KIR kernel harness generator (`kir gen-harness`).
//!
//! Emits a self-contained `.hip` harness containing:
//!   1. Mandatory `Kernel Specification` header block (target specs from `targets.zig`)
//!   2. `checked_bind`-style dtype / rank / alignment / overflow guard
//!   3. 10-second wall-clock budgeted standalone parity harness with deterministic inputs
//!   4. `2 * kTargetArch.l3_bytes()` cache-flushed microbenchmark with median/p95 latency & JSON receipt

const std = @import("std");
const targets = @import("targets.zig");

pub const DType = enum {
    f16,
    bf16,
    f32,
    i8,
    u8,
    i32,
    u32,

    pub fn cppEnum(self: DType) []const u8 {
        return switch (self) {
            .f16 => "Hix2DType::F16",
            .bf16 => "Hix2DType::BF16",
            .f32 => "Hix2DType::F32",
            .i8 => "Hix2DType::I8",
            .u8 => "Hix2DType::U8",
            .i32 => "Hix2DType::I32",
            .u32 => "Hix2DType::U32",
        };
    }

    pub fn cppElemType(self: DType) []const u8 {
        return switch (self) {
            .f16, .bf16 => "uint16_t",
            .f32 => "float",
            .i8 => "int8_t",
            .u8 => "uint8_t",
            .i32 => "int32_t",
            .u32 => "uint32_t",
        };
    }

    pub fn elemBytes(self: DType) u32 {
        return switch (self) {
            .f16, .bf16 => 2,
            .f32, .i32, .u32 => 4,
            .i8, .u8 => 1,
        };
    }
};

pub const HarnessSpec = struct {
    kernel: []const u8,
    arch: targets.ArchId = .gfx1030,
    dtype: DType = .f16,
    rank: u32 = 2,
    align_bytes: u32 = 16,
    m: u32 = 64,
    n: u32 = 4096,
    k: u32 = 4096,
    block_threads: u32 = 256,
    max_vgprs: u32 = 96,
    lds_bytes: u32 = 0,
    atol: f64 = 1e-2,
    rtol: f64 = 1e-2,
    warmup_iters: u32 = 10,
    bench_iters: u32 = 50,
};

fn parseDType(s: []const u8) ?DType {
    const info = @typeInfo(DType).@"enum";
    inline for (info.field_names, info.field_values) |fname, fval| {
        if (std.mem.eql(u8, s, fname)) return @fromBackingInt(@intCast(fval));
    }
    return null;
}

fn isValidCIdent(name: []const u8) bool {
    if (name.len == 0) return false;
    if (!(std.ascii.isAlphabetic(name[0]) or name[0] == '_')) return false;
    for (name[1..]) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_')) return false;
    }
    return true;
}

pub fn generateHarness(allocator: std.mem.Allocator, spec: HarnessSpec) ![]u8 {
    if (!isValidCIdent(spec.kernel)) return error.InvalidArgs;
    if (spec.rank < 1 or spec.rank > 4) return error.InvalidArgs;
    if (spec.align_bytes == 0 or (spec.align_bytes & (spec.align_bytes - 1)) != 0) return error.InvalidArgs;
    if (spec.block_threads == 0 or (spec.block_threads % 32) != 0) return error.InvalidArgs;

    const target = targets.specFor(spec.arch);
    if (spec.lds_bytes > target.lds_per_cu_bytes) return error.InvalidArgs;

    const l3_bytes = target.l3Bytes();
    const eff_flush_bytes = if (l3_bytes > 0) 2 * l3_bytes else 2 * target.l2Bytes();

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try w.print(
        \\// ============================================================================
        \\// Kernel Specification
        \\//   kernel        : {s}
        \\//   target_arch   : {s} (family={s}, wave={d}, cus={d})
        \\//   vgpr_budget   : max={d} (granule={d}, per_simd={d})
        \\//   lds_budget    : {d} / {d} bytes (banks={d}, granule={d})
        \\//   dtype / rank  : {s} / rank={d} (align={d}B)
        \\//   problem_shape : M={d} N={d} K={d} (block_threads={d})
        \\//   tolerances    : atol={e} rtol={e}
        \\//   parity_budget : 10000 ms (10s standalone gate)
        \\//   cache_flush   : 2 * kTargetArch.l3_bytes() = {d} bytes (L2 fallback: {d} bytes; compile target must match --arch)
        \\// ============================================================================
        \\
    ,
        .{
            spec.kernel,
            target.name(),
            target.family.name(),
            target.wave_size,
            target.default_cus,
            spec.max_vgprs,
            target.vgpr_granule,
            target.vgprs_per_simd,
            spec.lds_bytes,
            target.lds_per_cu_bytes,
            target.lds_banks,
            target.lds_alloc_granule,
            @tagName(spec.dtype),
            spec.rank,
            spec.align_bytes,
            spec.m,
            spec.n,
            spec.k,
            spec.block_threads,
            spec.atol,
            spec.rtol,
            eff_flush_bytes,
            2 * target.l2Bytes(),
        },
    );
    try w.print(
        \\
        \\#include <algorithm>
        \\#include <chrono>
        \\#include <cmath>
        \\#include <cstdint>
        \\#include <cstdio>
        \\#include <cstdlib>
        \\#include <limits>
        \\#include <new>
        \\#include <vector>
        \\#include "hix2_arch_spec.h"
        \\#ifndef HIX2_HOST_REF_ONLY
        \\#include <hip/hip_runtime.h>
        \\#endif
        \\
        \\namespace hix2_harness {{
        \\
        \\static constexpr uint32_t kBlockThreads = {d}u;
        \\static constexpr uint32_t kMaxVgprs = {d}u;
        \\static constexpr uint32_t kLdsBytes = {d}u;
        \\static constexpr uint32_t kAlignBytes = {d}u;
        \\static constexpr uint32_t kExpectedRank = {d}u;
        \\static constexpr uint32_t kParityBudgetMs = 10000u;
        \\static constexpr uint64_t kWarmupIters = {d}ull;
        \\static constexpr uint64_t kBenchIters = {d}ull;
        \\static constexpr double kAtol = {e};
        \\static constexpr double kRtol = {e};
        \\static constexpr uint64_t kCacheFlushBytes = (hix2_kir::kTargetArch.l3_bytes() > 0ull)
        \\    ? (2ull * hix2_kir::kTargetArch.l3_bytes())
        \\    : (2ull * hix2_kir::kTargetArch.l2_bytes());
        \\
        \\enum class Hix2DType : uint32_t {{ F16, BF16, F32, I8, U8, I32, U32 }};
        \\
        \\static constexpr Hix2DType kExpectedDType = {s};
        \\
        \\static inline size_t dtype_bytes(Hix2DType dt) {{
        \\    switch (dt) {{
        \\        case Hix2DType::F16:
        \\        case Hix2DType::BF16: return 2;
        \\        case Hix2DType::F32:
        \\        case Hix2DType::I32:
        \\        case Hix2DType::U32: return 4;
        \\        case Hix2DType::I8:
        \\        case Hix2DType::U8: return 1;
        \\    }}
        \\    return 0;
        \\}}
        \\
        \\struct Hix2TensorDesc {{
        \\    const void* ptr;
        \\    Hix2DType dtype;
        \\    uint32_t rank;
        \\    uint32_t shape[4];
        \\}};
        \\
        \\static inline bool checked_bind(
        \\    const char* name,
        \\    const Hix2TensorDesc& desc,
        \\    Hix2DType expected_dtype,
        \\    uint32_t expected_rank,
        \\    uint32_t align_bytes,
        \\    uint64_t* out_bytes = nullptr) {{
        \\    if (!desc.ptr) {{
        \\        std::fprintf(stderr, "[checked_bind FAIL] %s: null pointer\n", name);
        \\        return false;
        \\    }}
        \\    if (desc.dtype != expected_dtype) {{
        \\        std::fprintf(stderr, "[checked_bind FAIL] %s: dtype mismatch (%u != %u)\n",
        \\                     name, static_cast<unsigned>(desc.dtype), static_cast<unsigned>(expected_dtype));
        \\        return false;
        \\    }}
        \\    if (desc.rank != expected_rank || desc.rank == 0u || desc.rank > 4u) {{
        \\        std::fprintf(stderr, "[checked_bind FAIL] %s: rank mismatch (%u != %u)\n",
        \\                     name, desc.rank, expected_rank);
        \\        return false;
        \\    }}
        \\    if (align_bytes == 0u || (align_bytes & (align_bytes - 1u)) != 0u ||
        \\        (reinterpret_cast<uintptr_t>(desc.ptr) & (align_bytes - 1u)) != 0u) {{
        \\        std::fprintf(stderr, "[checked_bind FAIL] %s: ptr %p not aligned to %uB\n",
        \\                     name, desc.ptr, align_bytes);
        \\        return false;
        \\    }}
        \\    uint64_t elems = 1ull;
        \\    for (uint32_t d = 0; d < desc.rank; ++d) {{
        \\        if (desc.shape[d] == 0u) {{
        \\            std::fprintf(stderr, "[checked_bind FAIL] %s: zero extent at dim %u\n", name, d);
        \\            return false;
        \\        }}
        \\        if (elems > std::numeric_limits<uint64_t>::max() / desc.shape[d]) {{
        \\            std::fprintf(stderr, "[checked_bind FAIL] %s: element count overflow\n", name);
        \\            return false;
        \\        }}
        \\        elems *= desc.shape[d];
        \\    }}
        \\    const size_t bpe = dtype_bytes(desc.dtype);
        \\    if (bpe == 0 || elems > std::numeric_limits<uint64_t>::max() / bpe) {{
        \\        std::fprintf(stderr, "[checked_bind FAIL] %s: byte size overflow\n", name);
        \\        return false;
        \\    }}
        \\    if (out_bytes) *out_bytes = elems * bpe;
        \\    return true;
        \\}}
        \\
        \\static inline uint64_t splitmix64(uint64_t& state) {{
        \\    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
        \\    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        \\    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        \\    return z ^ (z >> 31);
        \\}}
        \\
        \\template <typename T>
        \\struct AlignedAlloc {{
        \\    using value_type = T;
        \\    AlignedAlloc() = default;
        \\    template <typename U> AlignedAlloc(const AlignedAlloc<U>&) noexcept {{}}
        \\    T* allocate(size_t n) {{
        \\        if (n > std::numeric_limits<size_t>::max() / sizeof(T)) throw std::bad_alloc();
        \\        const size_t align = std::max<size_t>(kAlignBytes, std::max<size_t>(alignof(T), alignof(void*)));
        \\        const size_t raw = n * sizeof(T);
        \\        if (raw > std::numeric_limits<size_t>::max() - (align - 1u)) throw std::bad_alloc();
        \\        const size_t bytes = ((raw + align - 1u) / align) * align;
        \\        void* p = std::aligned_alloc(align, bytes ? bytes : align);
        \\        if (!p) throw std::bad_alloc();
        \\        return static_cast<T*>(p);
        \\    }}
        \\    void deallocate(T* p, size_t) noexcept {{ std::free(p); }}
        \\    template <typename U> bool operator==(const AlignedAlloc<U>&) const noexcept {{ return true; }}
        \\    template <typename U> bool operator!=(const AlignedAlloc<U>&) const noexcept {{ return false; }}
        \\}};
        \\using AlignedVec = std::vector<float, AlignedAlloc<float>>;
        \\using ElemT = {s};
        \\using AlignedElemVec = std::vector<ElemT, AlignedAlloc<ElemT>>;
        \\static_assert(sizeof(ElemT) == {d}u, "ElemT width must match requested dtype");
        \\
        \\static inline void fill_deterministic(AlignedVec& buf, uint64_t seed) {{
        \\    uint64_t st = seed;
        \\    for (float& v : buf) {{
        \\        const double u = static_cast<double>(splitmix64(st) >> 11) * (1.0 / 9007199254740992.0);
        \\        v = static_cast<float>(u * 2.0 - 1.0);
        \\    }}
        \\}}
        \\
        \\struct ParityResult {{
        \\    bool passed;
        \\    double max_abs;
        \\    double max_rel;
        \\    double cos_sim;
        \\    uint64_t non_finite;
        \\    double elapsed_ms;
        \\}};
        \\
        \\static inline ParityResult check_parity(
        \\    const AlignedVec& ref,
        \\    const AlignedVec& got,
        \\    std::chrono::steady_clock::time_point t0) {{
        \\    ParityResult r{{false, 0.0, 0.0, 0.0, 0ull, 0.0}};
        \\    if (ref.size() != got.size() || ref.empty()) {{
        \\        r.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        \\        return r;
        \\    }}
        \\    double dot = 0.0, nr = 0.0, ng = 0.0;
        \\    for (size_t i = 0; i < ref.size(); ++i) {{
        \\        const float a = ref[i], b = got[i];
        \\        if (!std::isfinite(a) || !std::isfinite(b)) {{ r.non_finite++; continue; }}
        \\        const double diff = std::abs(static_cast<double>(a) - static_cast<double>(b));
        \\        const double rel = diff / (std::abs(static_cast<double>(a)) + 1e-8);
        \\        if (diff > r.max_abs) r.max_abs = diff;
        \\        if (rel > r.max_rel) r.max_rel = rel;
        \\        dot += static_cast<double>(a) * static_cast<double>(b);
        \\        nr += static_cast<double>(a) * static_cast<double>(a);
        \\        ng += static_cast<double>(b) * static_cast<double>(b);
        \\    }}
        \\    r.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 0.0;
        \\    const bool tol_ok = (r.max_abs <= kAtol + kRtol * std::sqrt(nr / ref.size()));
        \\    r.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        \\    r.passed = (r.non_finite == 0ull) && tol_ok && (r.elapsed_ms <= kParityBudgetMs);
        \\    return r;
        \\}}
        \\
        \\static inline void ref_{s}(
        \\    const AlignedVec& a,
        \\    const AlignedVec& b,
        \\    AlignedVec& out,
        \\    uint32_t m, uint32_t n, uint32_t k) {{
        \\    // TODO: replace stub with exact reference math for {s}.
        \\    for (uint32_t i = 0; i < m; ++i) {{
        \\        for (uint32_t j = 0; j < n; ++j) {{
        \\            double acc = 0.0;
        \\            for (uint32_t p = 0; p < k; ++p) acc += static_cast<double>(a[i * k + p]) * static_cast<double>(b[j * k + p]);
        \\            out[i * n + j] = static_cast<float>(acc);
        \\        }}
        \\    }}
        \\}}
        \\
        \\#ifndef HIX2_HOST_REF_ONLY
        \\__global__ void hix2_cache_flush_kernel(uint4* __restrict__ buf, uint64_t vec_count, uint32_t salt) {{
        \\    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        \\    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
        \\    const uint4 val{{salt, salt ^ 0xA5A5A5A5u, salt + 1u, salt ^ 0x5A5A5A5Au}};
        \\    for (; idx < vec_count; idx += stride) buf[idx] = val;
        \\}}
        \\#endif
        \\
        \\}} // namespace hix2_harness
        \\
    ,
        .{
            spec.block_threads,
            spec.max_vgprs,
            spec.lds_bytes,
            spec.align_bytes,
            spec.rank,
            spec.warmup_iters,
            spec.bench_iters,
            spec.atol,
            spec.rtol,
            spec.dtype.cppEnum(),
            spec.dtype.cppElemType(),
            spec.dtype.elemBytes(),
            spec.kernel,
            spec.kernel,
        },
    );
    try w.print(
        \\
        \\int main() {{
        \\    using namespace hix2_harness;
        \\    const uint32_t m = {d}u, n = {d}u, k = {d}u;
        \\    const auto t0 = std::chrono::steady_clock::now();
        \\    AlignedVec a(static_cast<size_t>(m) * k);
        \\    AlignedVec b(static_cast<size_t>(n) * k);
        \\    AlignedVec ref(static_cast<size_t>(m) * n, 0.0f);
        \\    AlignedVec got(static_cast<size_t>(m) * n, 0.0f);
        \\    AlignedElemVec a_dev(static_cast<size_t>(m) * k, ElemT{{}});
        \\    AlignedElemVec b_dev(static_cast<size_t>(n) * k, ElemT{{}});
        \\    AlignedElemVec got_dev(static_cast<size_t>(m) * n, ElemT{{}});
        \\    fill_deterministic(a, 0x123456789abcdef0ull);
        \\    fill_deterministic(b, 0xfedcba9876543210ull);
        \\
        \\    const uint32_t a_s0 = (kExpectedRank == 1u) ? (m * k) : m;
        \\    const uint32_t a_s1 = (kExpectedRank == 1u) ? 1u : k;
        \\    const uint32_t b_s0 = (kExpectedRank == 1u) ? (n * k) : n;
        \\    const uint32_t b_s1 = (kExpectedRank == 1u) ? 1u : k;
        \\    const uint32_t c_s0 = (kExpectedRank == 1u) ? (m * n) : m;
        \\    const uint32_t c_s1 = (kExpectedRank == 1u) ? 1u : n;
        \\    Hix2TensorDesc a_desc{{a_dev.data(), kExpectedDType, kExpectedRank, {{a_s0, a_s1, 1u, 1u}}}};
        \\    Hix2TensorDesc b_desc{{b_dev.data(), kExpectedDType, kExpectedRank, {{b_s0, b_s1, 1u, 1u}}}};
        \\    Hix2TensorDesc c_desc{{got_dev.data(), kExpectedDType, kExpectedRank, {{c_s0, c_s1, 1u, 1u}}}};
        \\    if (!checked_bind("a", a_desc, kExpectedDType, kExpectedRank, kAlignBytes) ||
        \\        !checked_bind("b", b_desc, kExpectedDType, kExpectedRank, kAlignBytes) ||
        \\        !checked_bind("out", c_desc, kExpectedDType, kExpectedRank, kAlignBytes)) {{
        \\        return 2;
        \\    }}
        \\
        \\#ifndef HIX2_HARNESS_HAS_CANDIDATE
        \\    std::printf("{{\"kernel\":\"{s}\",\"arch\":\"{s}\",\"status\":\"incomplete\",\"reason\":\"candidate launch not implemented\",\"flush_bytes\":%llu}}\n",
        \\                static_cast<unsigned long long>(kCacheFlushBytes));
        \\    return 4;
        \\#else
        \\    ref_{s}(a, b, ref, m, n, k);
        \\    // TODO: convert a/b into a_dev/b_dev (dtype={s}), launch {s} on device, and decode got_dev into `got`.
        \\    const ParityResult pr = check_parity(ref, got, t0);
        \\    std::printf("{{\"kernel\":\"{s}\",\"arch\":\"{s}\",\"parity_passed\":%s,\"max_abs\":%.6g,\"max_rel\":%.6g,\"cos_sim\":%.8f,\"non_finite\":%llu,\"parity_ms\":%.3f,\"flush_bytes\":%llu}}\n",
        \\                pr.passed ? "true" : "false", pr.max_abs, pr.max_rel, pr.cos_sim,
        \\                static_cast<unsigned long long>(pr.non_finite), pr.elapsed_ms,
        \\                static_cast<unsigned long long>(kCacheFlushBytes));
        \\    if (!pr.passed) return 1;
        \\#endif
        \\
        \\#ifndef HIX2_HOST_REF_ONLY
        \\    uint4* d_flush = nullptr;
        \\    const uint64_t flush_vecs = kCacheFlushBytes / sizeof(uint4);
        \\    if (hipMalloc(&d_flush, flush_vecs * sizeof(uint4)) != hipSuccess) return 3;
        \\    hipEvent_t ev0 = nullptr, ev1 = nullptr;
        \\    hipEventCreate(&ev0);
        \\    hipEventCreate(&ev1);
        \\    for (uint64_t w = 0; w < kWarmupIters; ++w) {{
        \\        hipLaunchKernelGGL(hix2_cache_flush_kernel, dim3(256), dim3(256), 0, 0, d_flush, flush_vecs, static_cast<uint32_t>(w));
        \\        // TODO: launch {s} warmup
        \\    }}
        \\    std::vector<float> samples_ms;
        \\    samples_ms.reserve(kBenchIters);
        \\    for (uint64_t it = 0; it < kBenchIters; ++it) {{
        \\        hipLaunchKernelGGL(hix2_cache_flush_kernel, dim3(256), dim3(256), 0, 0, d_flush, flush_vecs, static_cast<uint32_t>(it + 100));
        \\        hipEventRecord(ev0, 0);
        \\        // TODO: launch {s} timed
        \\        hipEventRecord(ev1, 0);
        \\        hipEventSynchronize(ev1);
        \\        float ms = 0.0f;
        \\        hipEventElapsedTime(&ms, ev0, ev1);
        \\        samples_ms.push_back(ms);
        \\    }}
        \\    std::sort(samples_ms.begin(), samples_ms.end());
        \\    const float med_ms = samples_ms[samples_ms.size() / 2];
        \\    const float p95_ms = samples_ms[(samples_ms.size() * 95) / 100];
        \\    std::printf("[MICROBENCH] kernel={s} arch={s} flush_bytes=%llu median_ms=%.4f p95_ms=%.4f\n",
        \\                static_cast<unsigned long long>(kCacheFlushBytes), med_ms, p95_ms);
        \\    hipEventDestroy(ev0);
        \\    hipEventDestroy(ev1);
        \\    hipFree(d_flush);
        \\#endif
        \\    return 0;
        \\}}
        \\
    ,
        .{
            spec.m,
            spec.n,
            spec.k,
            spec.kernel,
            target.name(),
            spec.kernel,
            @tagName(spec.dtype),
            spec.kernel,
            spec.kernel,
            target.name(),
            spec.kernel,
            spec.kernel,
            spec.kernel,
            target.name(),
        },
    );

    return aw.toOwnedSlice();
}

fn writeJsonString(out: anytype, s: []const u8) !void {
    try out.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try out.writeAll("\\\""),
            '\\' => try out.writeAll("\\\\"),
            '\n' => try out.writeAll("\\n"),
            '\r' => try out.writeAll("\\r"),
            '\t' => try out.writeAll("\\t"),
            else => if (c < 0x20) try out.print("\\u{x:0>4}", .{c}) else try out.writeByte(c),
        }
    }
    try out.writeByte('"');
}

pub fn runCli(
    allocator: std.mem.Allocator,
    io: std.Io,
    it: *std.process.Args.Iterator,
    out: anytype,
    err_w: anytype,
) !u8 {
    var spec = HarnessSpec{ .kernel = "" };
    var out_path: ?[]const u8 = null;
    var json_mode = false;

    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--kernel")) {
            spec.kernel = it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--arch")) {
            const a = it.next() orelse return error.InvalidArgs;
            spec.arch = targets.parseArchName(a) orelse {
                try err_w.print("gen-harness: unsupported --arch '{s}'\n", .{a});
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--dtype")) {
            const d = it.next() orelse return error.InvalidArgs;
            spec.dtype = parseDType(d) orelse {
                try err_w.print("gen-harness: unsupported --dtype '{s}'\n", .{d});
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--rank")) {
            spec.rank = std.fmt.parseInt(u32, it.next() orelse return error.InvalidArgs, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--align")) {
            spec.align_bytes = std.fmt.parseInt(u32, it.next() orelse return error.InvalidArgs, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--m")) {
            spec.m = std.fmt.parseInt(u32, it.next() orelse return error.InvalidArgs, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--n")) {
            spec.n = std.fmt.parseInt(u32, it.next() orelse return error.InvalidArgs, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--k")) {
            spec.k = std.fmt.parseInt(u32, it.next() orelse return error.InvalidArgs, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--block")) {
            spec.block_threads = std.fmt.parseInt(u32, it.next() orelse return error.InvalidArgs, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--max-vgprs")) {
            spec.max_vgprs = std.fmt.parseInt(u32, it.next() orelse return error.InvalidArgs, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--lds-bytes")) {
            spec.lds_bytes = std.fmt.parseInt(u32, it.next() orelse return error.InvalidArgs, 10) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--atol")) {
            spec.atol = std.fmt.parseFloat(f64, it.next() orelse return error.InvalidArgs) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--rtol")) {
            spec.rtol = std.fmt.parseFloat(f64, it.next() orelse return error.InvalidArgs) catch return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--out")) {
            out_path = it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json_mode = true;
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try out.writeAll("Usage: kir gen-harness --kernel <name> [--arch <gfx1030|...>] [--dtype f16|bf16|f32|i8|u8|i32|u32] [--rank 1..4] [--align <pow2>] [--m <n>] [--n <n>] [--k <n>] [--block <n>] [--max-vgprs <n>] [--lds-bytes <n>] [--atol <f>] [--rtol <f>] [--out <path>] [--json]\n");
            return 0;
        } else {
            try err_w.print("Unknown gen-harness flag: {s}\n", .{arg});
            return 2;
        }
    }

    if (spec.kernel.len == 0) {
        try err_w.writeAll("gen-harness: --kernel is required\n");
        return 2;
    }

    const code = generateHarness(allocator, spec) catch |err| {
        try err_w.print("gen-harness: invalid spec ({s})\n", .{@errorName(err)});
        return 2;
    };
    defer allocator.free(code);

    const target = targets.specFor(spec.arch);
    if (out_path) |op| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = op, .data = code });
        if (json_mode) {
            try out.print("{{\"kernel\":\"{s}\",\"arch\":\"{s}\",\"out\":", .{ spec.kernel, target.name() });
            try writeJsonString(out, op);
            try out.print(
                ",\"bytes\":{d},\"flush_bytes\":{d}}}\n",
                .{ code.len, if (target.l3Bytes() > 0) 2 * target.l3Bytes() else 2 * target.l2Bytes() },
            );
        } else {
            try out.print("Wrote harness ({d} bytes) to {s}\n", .{ code.len, op });
        }
    } else if (json_mode) {
        try out.print(
            "{{\"kernel\":\"{s}\",\"arch\":\"{s}\",\"bytes\":{d},\"flush_bytes\":{d},\"code\":",
            .{ spec.kernel, target.name(), code.len, if (target.l3Bytes() > 0) 2 * target.l3Bytes() else 2 * target.l2Bytes() },
        );
        try writeJsonString(out, code);
        try out.writeAll("}\n");
    } else {
        try out.writeAll(code);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "generateHarness emits Kernel Specification, checked_bind, 10s parity, and 2xL3 flush" {
    const allocator = std.testing.allocator;
    const code = try generateHarness(allocator, .{
        .kernel = "hix2_demo_gemm",
        .arch = .gfx1100,
        .dtype = .f16,
        .rank = 2,
        .align_bytes = 16,
        .m = 32,
        .n = 128,
        .k = 64,
        .max_vgprs = 96,
        .lds_bytes = 16384,
    });
    defer allocator.free(code);

    const required = [_][]const u8{
        "Kernel Specification",
        "hix2_demo_gemm",
        "gfx1100",
        "checked_bind(",
        "kParityBudgetMs = 10000u",
        "2ull * hix2_kir::kTargetArch.l3_bytes()",
        "hix2_cache_flush_kernel",
        "201326592", // 2 * 96 MiB L3 on gfx1100
        "ref_hix2_demo_gemm",
        "HIX2_HARNESS_HAS_CANDIDATE",
        "\\\"status\\\":\\\"incomplete\\\"",
        "std::aligned_alloc(",
        "AlignedVec",
        "AlignedElemVec",
        "sizeof(ElemT) == 2u",
    };
    for (required) |tok| {
        try std.testing.expect(std.mem.indexOf(u8, code, tok) != null);
    }
    try std.testing.expect(std.mem.indexOf(u8, code, "got = ref;") == null);
    try std.testing.expectError(error.InvalidArgs, generateHarness(allocator, .{ .kernel = "bad\"name" }));

    try std.testing.expectError(error.InvalidArgs, generateHarness(allocator, .{ .kernel = "k", .rank = 5 }));
    try std.testing.expectError(error.InvalidArgs, generateHarness(allocator, .{ .kernel = "k", .align_bytes = 12 }));
    try std.testing.expectError(error.InvalidArgs, generateHarness(allocator, .{ .kernel = "k", .block_threads = 48 }));
    try std.testing.expectError(error.InvalidArgs, generateHarness(allocator, .{ .kernel = "k", .lds_bytes = 131072 }));
}

test "writeJsonString escapes quotes, backslashes, and control characters" {
    const allocator = std.testing.allocator;
    var aw = std.Io.Writer.Allocating.init(allocator);
    defer aw.deinit();
    const raw_path = "out\\dir\"a\tb\n.hip";
    try aw.writer.writeAll("{\"out\":");
    try writeJsonString(&aw.writer, raw_path);
    try aw.writer.writeAll("}");
    const json_bytes = try aw.toOwnedSlice();
    defer allocator.free(json_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings(raw_path, parsed.value.object.get("out").?.string);
}
