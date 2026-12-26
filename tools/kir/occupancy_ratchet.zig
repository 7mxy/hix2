//! Deterministic CI ratchets for HIX2-KIR Pillar 3:
//!   1. Arch `#ifdef HIX2_RDNA*` & raw-intrinsic ratchet across `kernels/hip/**`
//!      (excluding `hix2_kir_*.h` core headers and Category D bespoke files
//!      listed in `docs/architecture/kir-migration-audit.md`).
//!   2. Wave32 occupancy-cliff ratchet over `kir check-isa` / `.kd` metrics
//!      against golden per-arch baselines (`gfx1011`, `gfx1030`, `gfx1100`).

const std = @import("std");
const planner = @import("planner.zig");
const targets = @import("targets.zig");

// ---------------------------------------------------------------------------
// 1. Arch `#ifdef` & Raw-Intrinsic Ratchet
// ---------------------------------------------------------------------------

pub const MetricKind = enum {
    arch_ifdef,
    v_dot2,
    sdot4,
    ds_bpermute,

    pub fn label(self: MetricKind) []const u8 {
        return switch (self) {
            .arch_ifdef => "HIX2_RDNA_ifdef",
            .v_dot2 => "v_dot2",
            .sdot4 => "sdot4",
            .ds_bpermute => "ds_bpermute",
        };
    }
};

pub const SourceCounts = struct {
    arch_ifdef: usize = 0,
    v_dot2: usize = 0,
    sdot4: usize = 0,
    ds_bpermute: usize = 0,

    pub fn get(self: SourceCounts, kind: MetricKind) usize {
        return switch (kind) {
            .arch_ifdef => self.arch_ifdef,
            .v_dot2 => self.v_dot2,
            .sdot4 => self.sdot4,
            .ds_bpermute => self.ds_bpermute,
        };
    }

    pub fn total(self: SourceCounts) usize {
        return self.arch_ifdef + self.v_dot2 + self.sdot4 + self.ds_bpermute;
    }

    pub fn isZero(self: SourceCounts) bool {
        return self.total() == 0;
    }
};

pub const SourceCeiling = struct {
    path: []const u8,
    arch_ifdef: usize = 0,
    v_dot2: usize = 0,
    sdot4: usize = 0,
    ds_bpermute: usize = 0,

    pub fn counts(self: SourceCeiling) SourceCounts {
        return .{
            .arch_ifdef = self.arch_ifdef,
            .v_dot2 = self.v_dot2,
            .sdot4 = self.sdot4,
            .ds_bpermute = self.ds_bpermute,
        };
    }
};

/// Category D ("Keep Bespoke") HIP files from `docs/architecture/kir-migration-audit.md`.
/// Persistent megakernels, Lean-verified sync/P2P headers, hardware probes, and tiny DMA/doorbell ops.
pub const CATEGORY_D_BESPOKE_HIP = [_][]const u8{
    "kernels/hip/common/blit_copy.hip",
    "kernels/hip/common/doorbell_ping.hip",
    "kernels/hip/common/hix2_mega_sync.h",
    "kernels/hip/common/hix2_p2p_common.h",
    "kernels/hip/common/kir_hw_probes.hip",
    "kernels/hip/deepseek41/dsv41_megakernel.hip",
    "kernels/hip/deepseek41/hix2_dsv41_mega_phases.h",
    "kernels/hip/inkling2/inkling2_megakernel.hip",
    "kernels/hip/qwen4/qwen4_megakernel.hip",
    "kernels/hip/qwen4/qwen4_mtp_megakernel.hip",
    "kernels/hip/qwen4/qwen4_verify_megakernel.hip",
    "kernels/hip/qwen4/qwen4_verify_moe.hip",
};

/// Exact baseline ceilings for `kernels/hip/**` as of `origin/main` (`056dde87`, incl. `#357` and `#359`).
/// Any unlisted clean/new file has an implicit ceiling of 0 on every metric.
/// When a file's count drops, lower its ceiling here (or remove once all zero) to lock in the win.
pub const BASELINE_SOURCE_CEILINGS = [_]SourceCeiling{
    .{ .path = "kernels/hip/common/dense_gemm.hip", .arch_ifdef = 2, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/common/hix2_arch_spec.h", .arch_ifdef = 1, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/common/hix2_common.h", .arch_ifdef = 1, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/common/hix2_dense_gemm.h", .arch_ifdef = 1, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/common/hix2_hi4_codec.h", .arch_ifdef = 0, .v_dot2 = 0, .sdot4 = 1, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/common/hix2_moe_sort.h", .arch_ifdef = 0, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 4 },
    .{ .path = "kernels/hip/common/hix2_rdna.h", .arch_ifdef = 7, .v_dot2 = 0, .sdot4 = 3, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/common/hix2_trellismx_lut.h", .arch_ifdef = 2, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 6 },
    .{ .path = "kernels/hip/common/hix2_wmma.h", .arch_ifdef = 1, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/common/p2p_allreduce.hip", .arch_ifdef = 1, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/common/solospec_emit.hip", .arch_ifdef = 4, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/deepseek41/dsv41_mhc.hip", .arch_ifdef = 1, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/deepseek41/dsv41_moe.hip", .arch_ifdef = 1, .v_dot2 = 0, .sdot4 = 4, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/deepseek41/dsv41_sparse_mla.hip", .arch_ifdef = 4, .v_dot2 = 0, .sdot4 = 21, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/deepseek41/dsv41_trellismx.hip", .arch_ifdef = 2, .v_dot2 = 0, .sdot4 = 29, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/glimmer/glimmer_ops.hip", .arch_ifdef = 7, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/inkling2/inkling2_prefill_attn.hip", .arch_ifdef = 2, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/inkling2/inkling2_vit.hip", .arch_ifdef = 7, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/lfm3/lfm3_block.hip", .arch_ifdef = 5, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 1 },
    .{ .path = "kernels/hip/lfm3/lfm3_vision.hip", .arch_ifdef = 1, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/mistral5/mistral5_vision.hip", .arch_ifdef = 1, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/quant/fitq2_quant_emit.hip", .arch_ifdef = 1, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/quant/hi2_v6.hip", .arch_ifdef = 8, .v_dot2 = 0, .sdot4 = 150, .ds_bpermute = 34 },
    .{ .path = "kernels/hip/quant/hi2_v6_gemm_emit.hip", .arch_ifdef = 30, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/quant/hi2_v7.hip", .arch_ifdef = 0, .v_dot2 = 0, .sdot4 = 8, .ds_bpermute = 1 },
    .{ .path = "kernels/hip/quant/hix2_hi2_v5_bn128.h", .arch_ifdef = 0, .v_dot2 = 0, .sdot4 = 8, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/quant/hix2_hi2_v6.h", .arch_ifdef = 0, .v_dot2 = 0, .sdot4 = 6, .ds_bpermute = 3 },
    .{ .path = "kernels/hip/quant/mxfp_gemm_emit.hip", .arch_ifdef = 1, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/quant/w4a4_prefill.hip", .arch_ifdef = 4, .v_dot2 = 0, .sdot4 = 2, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/qwen4/hix2_qsa_prefill.h", .arch_ifdef = 14, .v_dot2 = 0, .sdot4 = 46, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/qwen4/hix2_qwen4.h", .arch_ifdef = 9, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/qwen4/qwen4_gdn.hip", .arch_ifdef = 2, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/qwen4/qwen4_hc.hip", .arch_ifdef = 14, .v_dot2 = 0, .sdot4 = 20, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/qwen4/qwen4_moe.hip", .arch_ifdef = 0, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 1 },
    .{ .path = "kernels/hip/qwen4/qwen4_mtp.hip", .arch_ifdef = 0, .v_dot2 = 0, .sdot4 = 12, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/qwen4/qwen4_qsa.hip", .arch_ifdef = 10, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
    .{ .path = "kernels/hip/qwen4/qwen4_vision.hip", .arch_ifdef = 1, .v_dot2 = 0, .sdot4 = 0, .ds_bpermute = 0 },
};

pub const SourceViolation = struct {
    path: []u8,
    kind: MetricKind,
    actual: usize,
    ceiling: usize,
    is_new_file: bool,
};

pub const SourceImprovement = struct {
    path: []u8,
    kind: MetricKind,
    actual: usize,
    ceiling: usize,
};

pub const SourceRatchetReport = struct {
    files_scanned: usize = 0,
    files_excluded: usize = 0,
    violations: std.ArrayList(SourceViolation) = .empty,
    improvements: std.ArrayList(SourceImprovement) = .empty,

    pub fn passed(self: SourceRatchetReport) bool {
        return self.violations.items.len == 0;
    }

    pub fn deinit(self: *SourceRatchetReport, allocator: std.mem.Allocator) void {
        for (self.violations.items) |v| allocator.free(v.path);
        for (self.improvements.items) |imp| allocator.free(imp.path);
        self.violations.deinit(allocator);
        self.improvements.deinit(allocator);
    }
};

fn basename(path: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, path, '/')) |idx| return path[idx + 1 ..];
    return path;
}

pub fn isSourcePath(path: []const u8) bool {
    return std.mem.endsWith(u8, path, ".hip") or
        std.mem.endsWith(u8, path, ".h") or
        std.mem.endsWith(u8, path, ".hpp") or
        std.mem.endsWith(u8, path, ".cu") or
        std.mem.endsWith(u8, path, ".cpp");
}

pub fn isKirCoreHeader(path: []const u8) bool {
    const base = basename(path);
    return std.mem.startsWith(u8, base, "hix2_kir_") and std.mem.endsWith(u8, base, ".h");
}

fn normalizeRepoRelPath(raw: []const u8, buf: []u8) []const u8 {
    var s = raw;
    while (std.mem.startsWith(u8, s, "./") or std.mem.startsWith(u8, s, ".\\")) {
        s = s[2..];
    }
    var n: usize = 0;
    for (s) |ch| {
        if (n >= buf.len) break;
        const c: u8 = if (ch == '\\') '/' else ch;
        if (c == '/' and n > 0 and buf[n - 1] == '/') continue;
        buf[n] = c;
        n += 1;
    }
    return buf[0..n];
}

pub fn isCategoryDBespoke(path: []const u8) bool {
    var buf: [512]u8 = undefined;
    const norm = if (path.len <= buf.len) normalizeRepoRelPath(path, &buf) else path;
    for (CATEGORY_D_BESPOKE_HIP) |entry| {
        if (std.mem.eql(u8, norm, entry)) return true;
    }
    return false;
}

pub fn isExcludedHipFile(path: []const u8) bool {
    return isKirCoreHeader(path) or isCategoryDBespoke(path);
}

fn isIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn stripCommentsKeepStrings(allocator: std.mem.Allocator, content: []const u8) ![]u8 {
    var out = try std.ArrayList(u8).initCapacity(allocator, content.len);
    errdefer out.deinit(allocator);

    var i: usize = 0;
    var in_block = false;
    var quote: u8 = 0;
    while (i < content.len) {
        const c = content[i];
        if (in_block) {
            if (i + 1 < content.len and c == '*' and content[i + 1] == '/') {
                in_block = false;
                i += 2;
                try out.append(allocator, ' ');
            } else {
                if (c == '\n') try out.append(allocator, '\n');
                i += 1;
            }
            continue;
        }
        if (quote != 0) {
            try out.append(allocator, c);
            if (c == '\\' and i + 1 < content.len) {
                i += 1;
                try out.append(allocator, content[i]);
            } else if (c == quote) {
                quote = 0;
            }
            i += 1;
            continue;
        }
        if (c == '"' or c == '\'') {
            quote = c;
            try out.append(allocator, c);
            i += 1;
            continue;
        }
        if (i + 1 < content.len and c == '/' and content[i + 1] == '/') {
            while (i < content.len and content[i] != '\n') : (i += 1) {}
            continue;
        }
        if (i + 1 < content.len and c == '/' and content[i + 1] == '*') {
            in_block = true;
            i += 2;
            continue;
        }
        try out.append(allocator, c);
        i += 1;
    }
    return out.toOwnedSlice(allocator);
}

fn countIdentPrefix(line: []const u8, pat: []const u8) usize {
    var cnt: usize = 0;
    var i: usize = 0;
    while (i + pat.len <= line.len) {
        const rel = std.mem.indexOf(u8, line[i..], pat) orelse break;
        const idx = i + rel;
        const left_ok = (idx == 0) or !isIdentChar(line[idx - 1]);
        if (left_ok) cnt += 1;
        i = idx + pat.len;
    }
    return cnt;
}

fn countSdot4Tokens(line: []const u8) usize {
    var cnt: usize = 0;
    var i: usize = 0;
    while (i < line.len) {
        if (!isIdentChar(line[i])) {
            i += 1;
            continue;
        }
        const start = i;
        while (i < line.len and isIdentChar(line[i])) : (i += 1) {}
        const tok = line[start..i];
        if (std.mem.eql(u8, tok, "__builtin_amdgcn_sdot4") or
            std.mem.eql(u8, tok, "sdot4_i8") or
            std.mem.eql(u8, tok, "sdot4") or
            std.mem.eql(u8, tok, "hix2_v6_sdot4") or
            std.mem.eql(u8, tok, "hix2_qsa_sdot4_init"))
        {
            cnt += 1;
        }
    }
    return cnt;
}

fn isArchIfdefLine(line: []const u8) bool {
    const t = std.mem.trimStart(u8, line, " \t");
    if (t.len == 0 or t[0] != '#') return false;
    const rest = std.mem.trimStart(u8, t[1..], " \t");
    const keywords = [_][]const u8{ "ifdef", "ifndef", "if", "elif" };
    for (keywords) |kw| {
        if (std.mem.startsWith(u8, rest, kw)) {
            if (rest.len == kw.len or rest[kw.len] == ' ' or rest[kw.len] == '\t' or rest[kw.len] == '(') {
                return countIdentPrefix(rest[kw.len..], "HIX2_RDNA") > 0;
            }
        }
    }
    return false;
}

/// Count arch `#ifdef HIX2_RDNA*` directives and raw intrinsic occurrences
/// inside comment-stripped HIP/C++ source (inline asm strings remain scanned).
pub fn countSourceText(allocator: std.mem.Allocator, content: []const u8) !SourceCounts {
    const clean = try stripCommentsKeepStrings(allocator, content);
    defer allocator.free(clean);

    var counts = SourceCounts{};
    var it = std.mem.splitScalar(u8, clean, '\n');
    while (it.next()) |line| {
        if (isArchIfdefLine(line)) counts.arch_ifdef += 1;
        counts.v_dot2 += countIdentPrefix(line, "v_dot2");
        counts.sdot4 += countSdot4Tokens(line);
        counts.ds_bpermute += countIdentPrefix(line, "ds_bpermute") +
            countIdentPrefix(line, "__builtin_amdgcn_ds_bpermute");
    }
    return counts;
}

fn findCeiling(ceilings: []const SourceCeiling, rel_path: []const u8) ?SourceCeiling {
    for (ceilings) |c| {
        if (std.mem.eql(u8, c.path, rel_path)) return c;
    }
    return null;
}

pub fn checkSourceTextAgainstCeilings(
    allocator: std.mem.Allocator,
    report: *SourceRatchetReport,
    rel_path: []const u8,
    content: []const u8,
    ceilings: []const SourceCeiling,
) !void {
    if (isExcludedHipFile(rel_path)) {
        report.files_excluded += 1;
        return;
    }
    report.files_scanned += 1;

    const actual = try countSourceText(allocator, content);
    const entry = findCeiling(ceilings, rel_path);
    const allowed = if (entry) |e| e.counts() else SourceCounts{};
    const is_new_file = (entry == null);

    inline for ([_]MetricKind{ .arch_ifdef, .v_dot2, .sdot4, .ds_bpermute }) |kind| {
        const a = kind_get: {
            break :kind_get actual.get(kind);
        };
        const c = allowed.get(kind);
        if (a > c) {
            try report.violations.append(allocator, .{
                .path = try allocator.dupe(u8, rel_path),
                .kind = kind,
                .actual = a,
                .ceiling = c,
                .is_new_file = is_new_file,
            });
        } else if (a < c) {
            try report.improvements.append(allocator, .{
                .path = try allocator.dupe(u8, rel_path),
                .kind = kind,
                .actual = a,
                .ceiling = c,
            });
        }
    }
}

fn scanHipDirRecursive(
    allocator: std.mem.Allocator,
    io: std.Io,
    report: *SourceRatchetReport,
    fs_dir: []const u8,
    rel_dir: []const u8,
    ceilings: []const SourceCeiling,
) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, fs_dir, .{ .iterate = true });
    defer dir.close(io);

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        const fs_child = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ fs_dir, entry.name });
        defer allocator.free(fs_child);
        const rel_child = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_dir, entry.name });
        defer allocator.free(rel_child);
        switch (entry.kind) {
            .directory => try scanHipDirRecursive(allocator, io, report, fs_child, rel_child, ceilings),
            .file => {
                if (isSourcePath(rel_child)) {
                    if (isExcludedHipFile(rel_child)) {
                        report.files_excluded += 1;
                        continue;
                    }
                    const data = try std.Io.Dir.cwd().readFileAlloc(io, fs_child, allocator, .limited(16 * 1024 * 1024));
                    defer allocator.free(data);
                    try checkSourceTextAgainstCeilings(allocator, report, rel_child, data, ceilings);
                }
            },
            else => {},
        }
    }
}

pub fn scanHipDirAgainstCeilings(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    ceilings: []const SourceCeiling,
) !SourceRatchetReport {
    var report = SourceRatchetReport{};
    errdefer report.deinit(allocator);
    const fs_dir = try std.fmt.allocPrint(allocator, "{s}/kernels/hip", .{root_dir});
    defer allocator.free(fs_dir);
    try scanHipDirRecursive(allocator, io, &report, fs_dir, "kernels/hip", ceilings);
    return report;
}

pub fn formatSourceRatchetReport(w: anytype, report: SourceRatchetReport) !void {
    for (report.violations.items) |v| {
        const tag = if (v.is_new_file) "NEW-FILE" else "CEILING";
        try w.print(
            "[RATCHET FAIL:{s}] {s} ({s}): {d} > ceiling {d}\n",
            .{ tag, v.path, v.kind.label(), v.actual, v.ceiling },
        );
    }
    for (report.improvements.items) |imp| {
        try w.print(
            "[RATCHET IMPROVED] {s} ({s}): {d} < ceiling {d} (ratchet down BASELINE_SOURCE_CEILINGS)\n",
            .{ imp.path, imp.kind.label(), imp.actual, imp.ceiling },
        );
    }
    try w.print(
        "kir source-ratchet: {d} scanned, {d} excluded, {d} violations, {d} improvements\n",
        .{ report.files_scanned, report.files_excluded, report.violations.items.len, report.improvements.items.len },
    );
}

// ---------------------------------------------------------------------------
// 2. Wave32 Occupancy-Cliff Ratchet
// ---------------------------------------------------------------------------

pub const IsaMetrics = struct {
    kernel: []const u8,
    mcpu: []const u8,
    vgpr_count: u32,
    kd: u32,
    waves_per_simd: ?u32 = null,
    vgpr_spill: u32 = 0,
    sgpr_spill: u32 = 0,
    scratch_bytes: u32 = 0,
};

pub const OccupancyBaseline = struct {
    arch: []const u8,
    kernel: []const u8,
    max_vgprs: u32,
    min_waves_per_simd: u32,
};

/// Golden Wave32 occupancy baselines anchored to `build.zig` `KernelAuditSpec` ceilings
/// across `gfx1011` (RDNA1: 1024 VGPR/SIMD, g=16, max=20w),
/// `gfx1030` (RDNA2: 1024 VGPR/SIMD, g=16, max=16w), and
/// `gfx1100` (RDNA3: 1536 VGPR/SIMD, g=24, max=16w).
pub const GOLDEN_OCCUPANCY_BASELINES = [_]OccupancyBaseline{
    // gfx1011 (RDNA1)
    .{ .arch = "gfx1011", .kernel = "hix2_copy_f32", .max_vgprs = 16, .min_waves_per_simd = 20 },
    .{ .arch = "gfx1011", .kernel = "hix2_moe_weighted_accum_f32", .max_vgprs = 32, .min_waves_per_simd = 20 },
    .{ .arch = "gfx1011", .kernel = "hix2_softcap_argmax_f32", .max_vgprs = 32, .min_waves_per_simd = 20 },
    .{ .arch = "gfx1011", .kernel = "hix2_rms_norm_f32_to_f16", .max_vgprs = 48, .min_waves_per_simd = 20 },
    .{ .arch = "gfx1011", .kernel = "hix2_dense_gemv_f16", .max_vgprs = 48, .min_waves_per_simd = 20 },
    .{ .arch = "gfx1011", .kernel = "hix2_dense_gemv_f16_smalln", .max_vgprs = 64, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1011", .kernel = "hix2_sample_logits_f32", .max_vgprs = 64, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1011", .kernel = "hix2_dense_gemv_f16_m8", .max_vgprs = 80, .min_waves_per_simd = 12 },
    .{ .arch = "gfx1011", .kernel = "hix2_batched_dense_multi", .max_vgprs = 96, .min_waves_per_simd = 10 },
    // gfx1030 (RDNA2)
    .{ .arch = "gfx1030", .kernel = "hix2_copy_f32", .max_vgprs = 16, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1030", .kernel = "hix2_moe_weighted_accum_f32", .max_vgprs = 32, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1030", .kernel = "hix2_softcap_argmax_f32", .max_vgprs = 32, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1030", .kernel = "hix2_rms_norm_f32_to_f16", .max_vgprs = 48, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1030", .kernel = "hix2_dense_gemv_f16", .max_vgprs = 48, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1030", .kernel = "hix2_dense_gemv_f16_smalln", .max_vgprs = 64, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1030", .kernel = "hix2_sample_logits_f32", .max_vgprs = 64, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1030", .kernel = "hix2_dense_gemv_f16_m8", .max_vgprs = 80, .min_waves_per_simd = 12 },
    .{ .arch = "gfx1030", .kernel = "hix2_batched_dense_multi", .max_vgprs = 96, .min_waves_per_simd = 10 },
    // gfx1100 (RDNA3)
    .{ .arch = "gfx1100", .kernel = "hix2_copy_f32", .max_vgprs = 16, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1100", .kernel = "hix2_moe_weighted_accum_f32", .max_vgprs = 32, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1100", .kernel = "hix2_softcap_argmax_f32", .max_vgprs = 32, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1100", .kernel = "hix2_rms_norm_f32_to_f16", .max_vgprs = 48, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1100", .kernel = "hix2_dense_gemv_f16", .max_vgprs = 48, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1100", .kernel = "hix2_dense_gemv_f16_smalln", .max_vgprs = 64, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1100", .kernel = "hix2_sample_logits_f32", .max_vgprs = 64, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1100", .kernel = "hix2_dense_gemv_f16_m8", .max_vgprs = 80, .min_waves_per_simd = 16 },
    .{ .arch = "gfx1100", .kernel = "hix2_batched_dense_multi", .max_vgprs = 96, .min_waves_per_simd = 16 },
};

pub const OccupancyViolationKind = enum {
    occupancy_drop,
    vgpr_spill,
    sgpr_spill,
    scratch_nonzero,
    no_metrics,

    pub fn label(self: OccupancyViolationKind) []const u8 {
        return switch (self) {
            .occupancy_drop => "occupancy_drop",
            .vgpr_spill => "vgpr_spill",
            .sgpr_spill => "sgpr_spill",
            .scratch_nonzero => "scratch_nonzero",
            .no_metrics => "no_metrics",
        };
    }
};

pub const OccupancyViolation = struct {
    arch: []u8,
    kernel: []u8,
    kind: OccupancyViolationKind,
    actual: u32,
    expected: u32,
    detail: []u8,
};

pub const OccupancyImprovement = struct {
    arch: []u8,
    kernel: []u8,
    actual_vgprs: u32,
    baseline_vgprs: u32,
    actual_waves: u32,
    baseline_waves: u32,
};

pub const OccupancyRatchetReport = struct {
    checked: usize = 0,
    violations: std.ArrayList(OccupancyViolation) = .empty,
    improvements: std.ArrayList(OccupancyImprovement) = .empty,

    pub fn passed(self: OccupancyRatchetReport) bool {
        return self.violations.items.len == 0;
    }

    pub fn deinit(self: *OccupancyRatchetReport, allocator: std.mem.Allocator) void {
        for (self.violations.items) |v| {
            allocator.free(v.arch);
            allocator.free(v.kernel);
            allocator.free(v.detail);
        }
        for (self.improvements.items) |imp| {
            allocator.free(imp.arch);
            allocator.free(imp.kernel);
        }
        self.violations.deinit(allocator);
        self.improvements.deinit(allocator);
    }
};

fn parseLeadingU32(s: []const u8) ?u32 {
    const trimmed = std.mem.trimStart(u8, s, " \t");
    var end: usize = 0;
    while (end < trimmed.len and std.ascii.isDigit(trimmed[end])) : (end += 1) {}
    if (end == 0) return null;
    return std.fmt.parseInt(u32, trimmed[0..end], 10) catch null;
}

fn findKeyValueU32(line: []const u8, key: []const u8) ?u32 {
    const pos = std.mem.indexOf(u8, line, key) orelse return null;
    return parseLeadingU32(line[pos + key.len ..]);
}

/// Parse a `kir check-isa` text summary line:
/// `[ISA-AUDIT PASS] <kernel>: wave=32 vgpr=64/64 (kd=64, 16w/simd) sgpr=40 spill=0v/0s lds=0B scratch=0B`
pub fn parseCheckIsaTextLine(line: []const u8, default_mcpu: []const u8) ?IsaMetrics {
    const trimmed = std.mem.trim(u8, line, " \t\r");
    const pass_pfx = "[ISA-AUDIT PASS] ";
    const fail_pfx = "[ISA-AUDIT FAIL] ";
    const rest = if (std.mem.startsWith(u8, trimmed, pass_pfx))
        trimmed[pass_pfx.len..]
    else if (std.mem.startsWith(u8, trimmed, fail_pfx))
        trimmed[fail_pfx.len..]
    else
        return null;

    const colon = std.mem.indexOfScalar(u8, rest, ':') orelse return null;
    const kernel = std.mem.trim(u8, rest[0..colon], " \t");
    if (kernel.len == 0) return null;
    const body = rest[colon + 1 ..];

    const vgpr = findKeyValueU32(body, "vgpr=") orelse return null;
    const kd = findKeyValueU32(body, "kd=") orelse vgpr;
    var waves: ?u32 = null;
    if (std.mem.indexOf(u8, body, "w/simd")) |w_idx| {
        var start = w_idx;
        while (start > 0 and std.ascii.isDigit(body[start - 1])) : (start -= 1) {}
        if (start < w_idx) {
            waves = std.fmt.parseInt(u32, body[start..w_idx], 10) catch null;
        }
    }

    var vgpr_spill: u32 = 0;
    var sgpr_spill: u32 = 0;
    if (std.mem.indexOf(u8, body, "spill=")) |sp_idx| {
        const sp_rest = body[sp_idx + "spill=".len ..];
        vgpr_spill = parseLeadingU32(sp_rest) orelse 0;
        if (std.mem.indexOf(u8, sp_rest, "v/")) |slash| {
            sgpr_spill = parseLeadingU32(sp_rest[slash + 2 ..]) orelse 0;
        }
    }
    const scratch = findKeyValueU32(body, "scratch=") orelse 0;

    return .{
        .kernel = kernel,
        .mcpu = default_mcpu,
        .vgpr_count = vgpr,
        .kd = kd,
        .waves_per_simd = waves,
        .vgpr_spill = vgpr_spill,
        .sgpr_spill = sgpr_spill,
        .scratch_bytes = scratch,
    };
}

fn findJsonString(json: []const u8, key: []const u8) ?[]const u8 {
    var pat_buf: [64]u8 = undefined;
    const pat = std.fmt.bufPrint(&pat_buf, "\"{s}\":\"", .{key}) catch return null;
    const pos = std.mem.indexOf(u8, json, pat) orelse return null;
    const start = pos + pat.len;
    const end = std.mem.indexOfScalarPos(u8, json, start, '"') orelse return null;
    return json[start..end];
}

fn findJsonU32(json: []const u8, key: []const u8) ?u32 {
    var pat_buf: [64]u8 = undefined;
    const pat = std.fmt.bufPrint(&pat_buf, "\"{s}\":", .{key}) catch return null;
    const pos = std.mem.indexOf(u8, json, pat) orelse return null;
    return parseLeadingU32(json[pos + pat.len ..]);
}

/// Parse a `kir check-isa --json` single-line JSON report.
pub fn parseCheckIsaJsonLine(line: []const u8, default_mcpu: []const u8) ?IsaMetrics {
    const trimmed = std.mem.trim(u8, line, " \t\r");
    if (trimmed.len < 2 or trimmed[0] != '{') return null;
    const kernel = findJsonString(trimmed, "kernel") orelse return null;
    const mcpu = findJsonString(trimmed, "mcpu") orelse default_mcpu;
    const vgpr = findJsonU32(trimmed, "vgpr") orelse findJsonU32(trimmed, "vgpr_count") orelse return null;
    const kd = findJsonU32(trimmed, "kd_vgpr") orelse findJsonU32(trimmed, "kd") orelse vgpr;
    const waves = findJsonU32(trimmed, "effective_waves_per_simd") orelse
        findJsonU32(trimmed, "vgpr_waves_per_simd") orelse
        findJsonU32(trimmed, "waves_per_simd");
    return .{
        .kernel = kernel,
        .mcpu = mcpu,
        .vgpr_count = vgpr,
        .kd = kd,
        .waves_per_simd = waves,
        .vgpr_spill = findJsonU32(trimmed, "vgpr_spill") orelse 0,
        .sgpr_spill = findJsonU32(trimmed, "sgpr_spill") orelse 0,
        .scratch_bytes = findJsonU32(trimmed, "scratch_bytes") orelse 0,
    };
}

/// Parse a generic `.kd` key-value metrics line:
/// `kernel=<name> mcpu=gfx1030 vgpr_count=65 kd=65 waves_per_simd=12 vgpr_spill=0 sgpr_spill=0 scratch_bytes=0`
pub fn parseKdLineMetrics(line: []const u8, default_mcpu: []const u8) ?IsaMetrics {
    const trimmed = std.mem.trim(u8, line, " \t\r");
    const k_idx = std.mem.indexOf(u8, trimmed, "kernel=") orelse return null;
    const k_rest = trimmed[k_idx + "kernel=".len ..];
    var k_end: usize = 0;
    while (k_end < k_rest.len and k_rest[k_end] != ' ' and k_rest[k_end] != '\t' and k_rest[k_end] != ',' and k_rest[k_end] != ':') : (k_end += 1) {}
    if (k_end == 0) return null;
    const kernel = k_rest[0..k_end];

    var mcpu = default_mcpu;
    if (std.mem.indexOf(u8, trimmed, "mcpu=")) |m_idx| {
        const m_rest = trimmed[m_idx + "mcpu=".len ..];
        var m_end: usize = 0;
        while (m_end < m_rest.len and m_rest[m_end] != ' ' and m_rest[m_end] != '\t' and m_rest[m_end] != ',') : (m_end += 1) {}
        if (m_end > 0) mcpu = m_rest[0..m_end];
    }

    const vgpr = findKeyValueU32(trimmed, "vgpr_count=") orelse return null;
    const kd = findKeyValueU32(trimmed, "kd=") orelse vgpr;
    return .{
        .kernel = kernel,
        .mcpu = mcpu,
        .vgpr_count = vgpr,
        .kd = kd,
        .waves_per_simd = findKeyValueU32(trimmed, "waves_per_simd="),
        .vgpr_spill = findKeyValueU32(trimmed, "vgpr_spill=") orelse 0,
        .sgpr_spill = findKeyValueU32(trimmed, "sgpr_spill=") orelse 0,
        .scratch_bytes = findKeyValueU32(trimmed, "scratch_bytes=") orelse 0,
    };
}

/// Auto-detect and parse one line from `kir check-isa` (text or JSON) or `.kd` metrics output.
pub fn parseIsaMetricsLine(line: []const u8, default_mcpu: []const u8) ?IsaMetrics {
    if (parseCheckIsaJsonLine(line, default_mcpu)) |m| return m;
    if (parseCheckIsaTextLine(line, default_mcpu)) |m| return m;
    return parseKdLineMetrics(line, default_mcpu);
}

fn findOccupancyBaseline(
    baselines: []const OccupancyBaseline,
    mcpu: []const u8,
    kernel: []const u8,
) ?OccupancyBaseline {
    var arch_buf: [64]u8 = undefined;
    const norm_arch = if (targets.parseArchName(mcpu)) |id|
        id.name()
    else
        targets.normalizeArchBase(mcpu, &arch_buf);
    for (baselines) |b| {
        if (std.mem.eql(u8, b.arch, norm_arch) and std.mem.eql(u8, b.kernel, kernel)) {
            return b;
        }
    }
    return null;
}

fn addOccupancyViolation(
    allocator: std.mem.Allocator,
    report: *OccupancyRatchetReport,
    arch: []const u8,
    kernel: []const u8,
    kind: OccupancyViolationKind,
    actual: u32,
    expected: u32,
    detail: []const u8,
) !void {
    try report.violations.append(allocator, .{
        .arch = try allocator.dupe(u8, arch),
        .kernel = try allocator.dupe(u8, kernel),
        .kind = kind,
        .actual = actual,
        .expected = expected,
        .detail = try allocator.dupe(u8, detail),
    });
}

/// Validate one kernel's metrics against an optional baseline.
/// Spills (`vgpr_spill > 0`, `sgpr_spill > 0`) and scratch (`scratch_bytes > 0`) always fail
/// immediately even when no baseline entry exists.
/// Effective occupancy is bounded by `planner.calcWave32OccupancyForMcpu(mcpu, max(vgpr, kd))`
/// so a stale reported `waves_per_simd` cannot mask a `.kd` occupancy cliff.
pub fn checkIsaMetricsAgainstBaseline(
    allocator: std.mem.Allocator,
    report: *OccupancyRatchetReport,
    metrics: IsaMetrics,
    baseline_opt: ?OccupancyBaseline,
) !void {
    report.checked += 1;

    var buf: [200]u8 = undefined;
    if (metrics.vgpr_spill > 0) {
        const detail = try std.fmt.bufPrint(&buf, "vgpr_spill={d} > 0", .{metrics.vgpr_spill});
        try addOccupancyViolation(allocator, report, metrics.mcpu, metrics.kernel, .vgpr_spill, metrics.vgpr_spill, 0, detail);
    }
    if (metrics.sgpr_spill > 0) {
        const detail = try std.fmt.bufPrint(&buf, "sgpr_spill={d} > 0", .{metrics.sgpr_spill});
        try addOccupancyViolation(allocator, report, metrics.mcpu, metrics.kernel, .sgpr_spill, metrics.sgpr_spill, 0, detail);
    }
    if (metrics.scratch_bytes > 0) {
        const detail = try std.fmt.bufPrint(&buf, "scratch_bytes={d} > 0", .{metrics.scratch_bytes});
        try addOccupancyViolation(allocator, report, metrics.mcpu, metrics.kernel, .scratch_nonzero, metrics.scratch_bytes, 0, detail);
    }

    const eff_vgprs = @max(metrics.vgpr_count, metrics.kd);
    const hw_occ = planner.calcWave32OccupancyForMcpu(metrics.mcpu, eff_vgprs);
    const eff_waves = if (metrics.waves_per_simd) |reported|
        @min(reported, hw_occ.waves_per_simd)
    else
        hw_occ.waves_per_simd;

    if (baseline_opt) |b| {
        if (eff_waves < b.min_waves_per_simd) {
            const detail = try std.fmt.bufPrint(
                &buf,
                "occupancy cliff: {d}v (kd={d}, alloc={d}) yields {d}w/simd < baseline {d}w/simd",
                .{ metrics.vgpr_count, metrics.kd, hw_occ.vgpr_alloc, eff_waves, b.min_waves_per_simd },
            );
            try addOccupancyViolation(allocator, report, metrics.mcpu, metrics.kernel, .occupancy_drop, eff_waves, b.min_waves_per_simd, detail);
        } else if (eff_waves > b.min_waves_per_simd or eff_vgprs < b.max_vgprs) {
            try report.improvements.append(allocator, .{
                .arch = try allocator.dupe(u8, metrics.mcpu),
                .kernel = try allocator.dupe(u8, metrics.kernel),
                .actual_vgprs = eff_vgprs,
                .baseline_vgprs = b.max_vgprs,
                .actual_waves = eff_waves,
                .baseline_waves = b.min_waves_per_simd,
            });
        }
    }
}

pub fn checkIsaOutputAgainstBaselines(
    allocator: std.mem.Allocator,
    output: []const u8,
    default_mcpu: []const u8,
    baselines: []const OccupancyBaseline,
) !OccupancyRatchetReport {
    var report = OccupancyRatchetReport{};
    errdefer report.deinit(allocator);

    var it = std.mem.splitScalar(u8, output, '\n');
    while (it.next()) |line| {
        const metrics = parseIsaMetricsLine(line, default_mcpu) orelse continue;
        const baseline = findOccupancyBaseline(baselines, metrics.mcpu, metrics.kernel);
        try checkIsaMetricsAgainstBaseline(allocator, &report, metrics, baseline);
    }
    if (report.checked == 0) {
        try addOccupancyViolation(
            allocator,
            &report,
            default_mcpu,
            "<log>",
            .no_metrics,
            0,
            1,
            "no check-isa or .kd kernel metrics parsed from occupancy log (fail-closed)",
        );
    }
    return report;
}

pub fn formatOccupancyRatchetReport(w: anytype, report: OccupancyRatchetReport) !void {
    for (report.violations.items) |v| {
        try w.print(
            "[OCC-RATCHET FAIL:{s}] {s}/{s}: {s}\n",
            .{ v.kind.label(), v.arch, v.kernel, v.detail },
        );
    }
    for (report.improvements.items) |imp| {
        try w.print(
            "[OCC-RATCHET IMPROVED] {s}/{s}: {d}v/{d}w/simd beats baseline {d}v/{d}w/simd (ratchet down)\n",
            .{ imp.arch, imp.kernel, imp.actual_vgprs, imp.actual_waves, imp.baseline_vgprs, imp.baseline_waves },
        );
    }
    try w.print(
        "kir occupancy-ratchet: {d} checked, {d} violations, {d} improvements\n",
        .{ report.checked, report.violations.items.len, report.improvements.items.len },
    );
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "source ratchet: exact baseline pass" {
    const allocator = std.testing.allocator;
    const ceilings = [_]SourceCeiling{
        .{ .path = "kernels/hip/common/sample.hip", .arch_ifdef = 1, .v_dot2 = 1, .sdot4 = 1, .ds_bpermute = 1 },
    };
    const src =
        \\#ifdef HIX2_RDNA2
        \\__device__ int f(int a, int b, int c) {
        \\    asm volatile("v_dot2_f32_f16 v0, v1, v2, v0");
        \\    int d = __builtin_amdgcn_sdot4(a, b, c, false);
        \\    return __builtin_amdgcn_ds_bpermute(0, d);
        \\}
        \\#endif
    ;
    var rep = SourceRatchetReport{};
    defer rep.deinit(allocator);
    try checkSourceTextAgainstCeilings(allocator, &rep, "kernels/hip/common/sample.hip", src, &ceilings);
    try std.testing.expect(rep.passed());
    try std.testing.expectEqual(@as(usize, 1), rep.files_scanned);
    try std.testing.expectEqual(@as(usize, 0), rep.violations.items.len);
    try std.testing.expectEqual(@as(usize, 0), rep.improvements.items.len);
}

test "source ratchet: ceiling regression fail" {
    const allocator = std.testing.allocator;
    const ceilings = [_]SourceCeiling{
        .{ .path = "kernels/hip/common/sample.hip", .arch_ifdef = 1, .v_dot2 = 0, .sdot4 = 1, .ds_bpermute = 0 },
    };
    const src =
        \\#ifdef HIX2_RDNA2
        \\#elif defined(HIX2_RDNA3)
        \\__device__ int f(int a, int b) {
        \\    int x = sdot4_i8(a, b, 0);
        \\    return sdot4_i8(a, b, x);
        \\}
        \\#endif
    ;
    var rep = SourceRatchetReport{};
    defer rep.deinit(allocator);
    try checkSourceTextAgainstCeilings(allocator, &rep, "kernels/hip/common/sample.hip", src, &ceilings);
    try std.testing.expect(!rep.passed());
    try std.testing.expectEqual(@as(usize, 2), rep.violations.items.len);
    try std.testing.expectEqual(MetricKind.arch_ifdef, rep.violations.items[0].kind);
    try std.testing.expectEqual(@as(usize, 2), rep.violations.items[0].actual);
    try std.testing.expectEqual(@as(usize, 1), rep.violations.items[0].ceiling);
    try std.testing.expect(!rep.violations.items[0].is_new_file);
    try std.testing.expectEqual(MetricKind.sdot4, rep.violations.items[1].kind);
    try std.testing.expectEqual(@as(usize, 2), rep.violations.items[1].actual);
}

test "source ratchet: new file introduction fail on all four metrics" {
    const allocator = std.testing.allocator;
    const src =
        \\#if defined(HIX2_RDNA3)
        \\__device__ int bad(int a, int b) {
        \\    asm volatile("v_dot2c_f32_f16 v0, v1, v2");
        \\    int s = __builtin_amdgcn_sdot4(a, b, 0, false);
        \\    return __builtin_amdgcn_ds_bpermute(4, s);
        \\}
        \\#endif
    ;
    var rep = SourceRatchetReport{};
    defer rep.deinit(allocator);
    try checkSourceTextAgainstCeilings(allocator, &rep, "kernels/hip/common/brand_new.hip", src, &.{});
    try std.testing.expect(!rep.passed());
    try std.testing.expectEqual(@as(usize, 4), rep.violations.items.len);
    for (rep.violations.items) |v| {
        try std.testing.expect(v.is_new_file);
        try std.testing.expectEqual(@as(usize, 0), v.ceiling);
        try std.testing.expectEqual(@as(usize, 1), v.actual);
    }
}

test "source ratchet: count drop improvement passes and reports ratchet-down" {
    const allocator = std.testing.allocator;
    const ceilings = [_]SourceCeiling{
        .{ .path = "kernels/hip/quant/migrated.hip", .arch_ifdef = 3, .v_dot2 = 0, .sdot4 = 4, .ds_bpermute = 2 },
    };
    const src =
        \\#ifdef HIX2_RDNA2
        \\__device__ int f(int a, int b) { return sdot4_i8(a, b, 0); }
        \\#endif
    ;
    var rep = SourceRatchetReport{};
    defer rep.deinit(allocator);
    try checkSourceTextAgainstCeilings(allocator, &rep, "kernels/hip/quant/migrated.hip", src, &ceilings);
    try std.testing.expect(rep.passed());
    try std.testing.expectEqual(@as(usize, 0), rep.violations.items.len);
    try std.testing.expectEqual(@as(usize, 3), rep.improvements.items.len);
}

test "source ratchet: excludes Category D bespoke files and hix2_kir_* headers" {
    const allocator = std.testing.allocator;
    const dirty =
        \\#ifdef HIX2_RDNA2
        \\asm volatile("v_dot2_f32_f16 v0, v1, v2, v0");
        \\int x = __builtin_amdgcn_sdot4(a, b, 0, false);
        \\int y = __builtin_amdgcn_ds_bpermute(0, x);
        \\#endif
    ;
    var rep = SourceRatchetReport{};
    defer rep.deinit(allocator);
    try checkSourceTextAgainstCeilings(allocator, &rep, "kernels/hip/common/hix2_kir_mma.h", dirty, &.{});
    try checkSourceTextAgainstCeilings(allocator, &rep, "kernels/hip/qwen4/qwen4_megakernel.hip", dirty, &.{});
    try checkSourceTextAgainstCeilings(allocator, &rep, "kernels/hip/common/hix2_mega_sync.h", dirty, &.{});
    try checkSourceTextAgainstCeilings(allocator, &rep, "kernels/hip/common/hix2_p2p_common.h", dirty, &.{});
    try checkSourceTextAgainstCeilings(allocator, &rep, "kernels/hip/common/blit_copy.hip", dirty, &.{});
    try checkSourceTextAgainstCeilings(allocator, &rep, "kernels/hip/common/doorbell_ping.hip", dirty, &.{});
    try std.testing.expect(rep.passed());
    try std.testing.expectEqual(@as(usize, 0), rep.files_scanned);
    try std.testing.expectEqual(@as(usize, 6), rep.files_excluded);
}

test "source ratchet: bespoke exclusion matches exact normalized repo-relative paths only" {
    const allocator = std.testing.allocator;
    const dirty =
        \\#ifdef HIX2_RDNA2
        \\int x = sdot4_i8(a, b, 0);
        \\#endif
    ;
    // Exact audited path (with optional leading ./) is excluded.
    var excl_rep = SourceRatchetReport{};
    defer excl_rep.deinit(allocator);
    try checkSourceTextAgainstCeilings(allocator, &excl_rep, "./kernels/hip/common/doorbell_ping.hip", dirty, &.{});
    try checkSourceTextAgainstCeilings(allocator, &excl_rep, "kernels/hip/common/blit_copy.hip", dirty, &.{});
    try std.testing.expect(excl_rep.passed());
    try std.testing.expectEqual(@as(usize, 2), excl_rep.files_excluded);

    // Same basename placed in another subdir MUST NOT be excluded.
    var bad_rep = SourceRatchetReport{};
    defer bad_rep.deinit(allocator);
    try checkSourceTextAgainstCeilings(allocator, &bad_rep, "kernels/hip/experimental/doorbell_ping.hip", dirty, &.{});
    try checkSourceTextAgainstCeilings(allocator, &bad_rep, "kernels/hip/experimental/blit_copy.hip", dirty, &.{});
    try std.testing.expect(!bad_rep.passed());
    try std.testing.expectEqual(@as(usize, 2), bad_rep.files_scanned);
    try std.testing.expectEqual(@as(usize, 0), bad_rep.files_excluded);
    try std.testing.expectEqual(@as(usize, 4), bad_rep.violations.items.len);
    try std.testing.expectEqualStrings("kernels/hip/experimental/doorbell_ping.hip", bad_rep.violations.items[0].path);
    try std.testing.expect(bad_rep.violations.items[0].is_new_file);
}

test "source ratchet: ignores comments and avoids false positives on symbol names" {
    const allocator = std.testing.allocator;
    const src =
        \\// #ifdef HIX2_RDNA2
        \\/* v_dot2_f32_f16 sdot4_i8 __builtin_amdgcn_ds_bpermute */
        \\constexpr bool supports_portable_sdot4() { return true; }
        \\__global__ void hix2_kir_portable_i8_sdot4() {}
        \\__global__ void hix2_mxfp8_w8a8_sdot4_gemm_64x128() {}
    ;
    const counts = try countSourceText(allocator, src);
    try std.testing.expect(counts.isZero());
}

test "occupancy ratchet: detects gfx1030 64v 16w -> 65v 12w cliff step-down" {
    const allocator = std.testing.allocator;
    const baseline = OccupancyBaseline{
        .arch = "gfx1030",
        .kernel = "hix2_dense_gemv_f16_smalln",
        .max_vgprs = 64,
        .min_waves_per_simd = 16,
    };

    // Exact 64v -> 16w/simd passes.
    var pass_rep = OccupancyRatchetReport{};
    defer pass_rep.deinit(allocator);
    const ok_m = parseCheckIsaTextLine(
        "[ISA-AUDIT PASS] hix2_dense_gemv_f16_smalln: wave=32 vgpr=64/64 (kd=64, 16w/simd) sgpr=40 spill=0v/0s lds=0B scratch=0B",
        "gfx1030",
    ).?;
    try checkIsaMetricsAgainstBaseline(allocator, &pass_rep, ok_m, baseline);
    try std.testing.expect(pass_rep.passed());
    try std.testing.expectEqual(@as(usize, 0), pass_rep.improvements.items.len);

    // 65v -> 12w/simd fails immediately (even if a stale line claimed 16w/simd).
    var fail_rep = OccupancyRatchetReport{};
    defer fail_rep.deinit(allocator);
    const cliff_m = parseKdLineMetrics(
        "kernel=hix2_dense_gemv_f16_smalln mcpu=gfx1030 vgpr_count=65 kd=65 waves_per_simd=16 vgpr_spill=0 sgpr_spill=0 scratch_bytes=0",
        "gfx1030",
    ).?;
    try checkIsaMetricsAgainstBaseline(allocator, &fail_rep, cliff_m, baseline);
    try std.testing.expect(!fail_rep.passed());
    try std.testing.expectEqual(@as(usize, 1), fail_rep.violations.items.len);
    try std.testing.expectEqual(OccupancyViolationKind.occupancy_drop, fail_rep.violations.items[0].kind);
    try std.testing.expectEqual(@as(u32, 12), fail_rep.violations.items[0].actual);
    try std.testing.expectEqual(@as(u32, 16), fail_rep.violations.items[0].expected);
}

test "occupancy ratchet: fails on vgpr_spill, sgpr_spill, and scratch_bytes > 0" {
    const allocator = std.testing.allocator;
    const output =
        \\[ISA-AUDIT PASS] k_vspill: wave=32 vgpr=48/48 (kd=48, 16w/simd) sgpr=32 spill=2v/0s lds=0B scratch=0B
        \\[ISA-AUDIT PASS] k_sspill: wave=32 vgpr=48/48 (kd=48, 16w/simd) sgpr=64 spill=0v/4s lds=0B scratch=0B
        \\{"kernel":"k_scratch","mcpu":"gfx1100","vgpr":48,"kd_vgpr":48,"sgpr":32,"lds_bytes":0,"scratch_bytes":64,"vgpr_spill":0,"sgpr_spill":0,"vgpr_waves_per_simd":16,"lds_waves_per_simd":null,"effective_waves_per_simd":16}
    ;
    var rep = try checkIsaOutputAgainstBaselines(allocator, output, "gfx1030", &GOLDEN_OCCUPANCY_BASELINES);
    defer rep.deinit(allocator);
    try std.testing.expect(!rep.passed());
    try std.testing.expectEqual(@as(usize, 3), rep.checked);
    try std.testing.expectEqual(@as(usize, 3), rep.violations.items.len);
    try std.testing.expectEqual(OccupancyViolationKind.vgpr_spill, rep.violations.items[0].kind);
    try std.testing.expectEqual(OccupancyViolationKind.sgpr_spill, rep.violations.items[1].kind);
    try std.testing.expectEqual(OccupancyViolationKind.scratch_nonzero, rep.violations.items[2].kind);
}

test "occupancy ratchet: parses check-isa JSON across gfx1011, gfx1030, gfx1100 and reports improvements" {
    const allocator = std.testing.allocator;
    const output =
        \\{"kernel":"hix2_dense_gemv_f16","mcpu":"gfx1011","vgpr":48,"kd_vgpr":48,"sgpr":32,"lds_bytes":0,"scratch_bytes":0,"vgpr_spill":0,"sgpr_spill":0,"vgpr_waves_per_simd":20,"lds_waves_per_simd":null,"effective_waves_per_simd":20}
        \\{"kernel":"hix2_dense_gemv_f16_m8","mcpu":"gfx1030","vgpr":64,"kd_vgpr":64,"sgpr":48,"lds_bytes":0,"scratch_bytes":0,"vgpr_spill":0,"sgpr_spill":0,"vgpr_waves_per_simd":16,"lds_waves_per_simd":null,"effective_waves_per_simd":16}
        \\{"kernel":"hix2_batched_dense_multi","mcpu":"gfx1100","vgpr":96,"kd_vgpr":96,"sgpr":56,"lds_bytes":0,"scratch_bytes":0,"vgpr_spill":0,"sgpr_spill":0,"vgpr_waves_per_simd":16,"lds_waves_per_simd":null,"effective_waves_per_simd":16}
    ;
    var rep = try checkIsaOutputAgainstBaselines(allocator, output, "gfx1030", &GOLDEN_OCCUPANCY_BASELINES);
    defer rep.deinit(allocator);
    try std.testing.expect(rep.passed());
    try std.testing.expectEqual(@as(usize, 3), rep.checked);
    try std.testing.expectEqual(@as(usize, 0), rep.violations.items.len);
    // gfx1030 hix2_dense_gemv_f16_m8 improved from 80v/12w -> 64v/16w.
    try std.testing.expectEqual(@as(usize, 1), rep.improvements.items.len);
    try std.testing.expectEqualStrings("hix2_dense_gemv_f16_m8", rep.improvements.items[0].kernel);
    try std.testing.expectEqual(@as(u32, 16), rep.improvements.items[0].actual_waves);
    try std.testing.expectEqual(@as(u32, 12), rep.improvements.items[0].baseline_waves);
}

test "occupancy ratchet: fails closed on empty or error-only log output" {
    const allocator = std.testing.allocator;
    var empty_rep = try checkIsaOutputAgainstBaselines(allocator, "", "gfx1030", &GOLDEN_OCCUPANCY_BASELINES);
    defer empty_rep.deinit(allocator);
    try std.testing.expect(!empty_rep.passed());
    try std.testing.expectEqual(@as(usize, 0), empty_rep.checked);
    try std.testing.expectEqual(@as(usize, 1), empty_rep.violations.items.len);
    try std.testing.expectEqual(OccupancyViolationKind.no_metrics, empty_rep.violations.items[0].kind);

    const err_only =
        \\[ISA-AUDIT FAIL] hix2_dense_gemv_f16: missing ELF section
        \\error: FileNotFound
    ;
    var err_rep = try checkIsaOutputAgainstBaselines(allocator, err_only, "gfx1030", &GOLDEN_OCCUPANCY_BASELINES);
    defer err_rep.deinit(allocator);
    try std.testing.expect(!err_rep.passed());
    try std.testing.expectEqual(@as(usize, 0), err_rep.checked);
    try std.testing.expectEqual(@as(usize, 1), err_rep.violations.items.len);
    try std.testing.expectEqual(OccupancyViolationKind.no_metrics, err_rep.violations.items[0].kind);
}

test "source ratchet: scans .cpp files under kernels/hip" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "kernels/hip/common");
    try tmp.dir.writeFile(io, .{
        .sub_path = "kernels/hip/common/bad_host.cpp",
        .data =
        \\#ifdef HIX2_RDNA2
        \\int bad(int a, int b) { return sdot4_i8(a, b, 0); }
        \\#endif
        ,
    });
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const root_path = path_buf[0..root_len];

    var rep = try scanHipDirAgainstCeilings(allocator, io, root_path, &.{});
    defer rep.deinit(allocator);
    try std.testing.expect(!rep.passed());
    try std.testing.expectEqual(@as(usize, 1), rep.files_scanned);
    try std.testing.expectEqual(@as(usize, 2), rep.violations.items.len);
    try std.testing.expectEqualStrings("kernels/hip/common/bad_host.cpp", rep.violations.items[0].path);
    try std.testing.expect(rep.violations.items[0].is_new_file);
}

test "source ratchet: live scan sanity check against repo kernels/hip" {
    const allocator = std.testing.allocator;
    var rep = try scanHipDirAgainstCeilings(allocator, std.testing.io, ".", &BASELINE_SOURCE_CEILINGS);
    defer rep.deinit(allocator);
    if (!rep.passed() or rep.improvements.items.len > 0) {
        var buf: [4096]u8 = undefined;
        var bw = std.Io.File.stderr().writer(std.testing.io, &buf);
        formatSourceRatchetReport(&bw.interface, rep) catch {};
        bw.interface.flush() catch {};
    }
    try std.testing.expect(rep.files_scanned > 50);
    try std.testing.expect(rep.files_excluded >= 30);
    try std.testing.expect(rep.passed());
}
