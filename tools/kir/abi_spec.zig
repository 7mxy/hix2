//! Declarative single-source ABI & KernelBundle schema for HIX2-KIR.
//!
//! One Zig spec describes exact binary layouts (fields, fixed arrays, alignment,
//! expected byte sizes) and kernel bundle metadata (module name, entry symbols,
//! required/optional flag). `abi_emit.zig` compiles a single `AbiPackageSpec`
//! deterministically into:
//!   - C/HIP header (`static_assert(sizeof(...))` + `static_assert(offsetof(...))`)
//!   - Metal 4.0 MSL header (`static_assert(sizeof(...))` + `__builtin_offsetof`)
//!   - Zig `extern struct` + `comptime` `@sizeOf`/`@offsetOf` + `KernelBundle` metadata
//!
//! Zero runtime overhead, zero new `HIX2_*` environment variables.

const std = @import("std");

pub const FieldType = enum {
    u8,
    u16,
    u32,
    u64,
    i8,
    i16,
    i32,
    i64,
    f32,
    f64,

    pub fn sizeBytes(self: FieldType) usize {
        return switch (self) {
            .u8, .i8 => 1,
            .u16, .i16 => 2,
            .u32, .i32, .f32 => 4,
            .u64, .i64, .f64 => 8,
        };
    }

    pub fn alignBytes(self: FieldType) usize {
        return self.sizeBytes();
    }

    pub fn cType(self: FieldType) []const u8 {
        return switch (self) {
            .u8 => "uint8_t",
            .u16 => "uint16_t",
            .u32 => "uint32_t",
            .u64 => "uint64_t",
            .i8 => "int8_t",
            .i16 => "int16_t",
            .i32 => "int32_t",
            .i64 => "int64_t",
            .f32 => "float",
            .f64 => "double",
        };
    }

    pub fn mslType(self: FieldType) error{UnsupportedMetalFieldType}![]const u8 {
        return switch (self) {
            .f64 => error.UnsupportedMetalFieldType,
            else => self.cType(),
        };
    }

    pub fn zigType(self: FieldType) []const u8 {
        return switch (self) {
            .u8 => "u8",
            .u16 => "u16",
            .u32 => "u32",
            .u64 => "u64",
            .i8 => "i8",
            .i16 => "i16",
            .i32 => "i32",
            .i64 => "i64",
            .f32 => "f32",
            .f64 => "f64",
        };
    }

    pub fn zigZeroLiteral(self: FieldType) []const u8 {
        return switch (self) {
            .f32, .f64 => "0.0",
            else => "0",
        };
    }

    /// SPIR-V `ScalarBlockLayout` (`VK_EXT_scalar_block_layout`) type descriptor.
    pub fn spirvScalarType(self: FieldType) []const u8 {
        return switch (self) {
            .u8 => "OpTypeInt 8 0",
            .i8 => "OpTypeInt 8 1",
            .u16 => "OpTypeInt 16 0",
            .i16 => "OpTypeInt 16 1",
            .u32 => "OpTypeInt 32 0",
            .i32 => "OpTypeInt 32 1",
            .u64 => "OpTypeInt 64 0",
            .i64 => "OpTypeInt 64 1",
            .f32 => "OpTypeFloat 32",
            .f64 => "OpTypeFloat 64",
        };
    }
};

pub const SpirvFieldOffset = struct {
    name: []const u8,
    offset: usize,
    size: usize,
    array_stride: usize,
};

pub fn computeSpirvScalarLayout(
    allocator: std.mem.Allocator,
    s: StructSpec,
) ![]SpirvFieldOffset {
    const out = try allocator.alloc(SpirvFieldOffset, s.fields.len);
    var offset: usize = 0;
    for (s.fields, 0..) |f, i| {
        const align_b = f.ty.alignBytes();
        offset = std.mem.alignForward(usize, offset, align_b);
        const elem_sz = f.ty.sizeBytes();
        out[i] = .{
            .name = f.name,
            .offset = offset,
            .size = elem_sz * f.array_len,
            .array_stride = if (f.array_len > 1) elem_sz else 0,
        };
        offset += elem_sz * f.array_len;
    }
    return out;
}

test "computeSpirvScalarLayout matches C/Zig natural offsets" {
    const allocator = std.testing.allocator;
    const fields = [_]FieldSpec{
        .{ .name = "ptr", .ty = .u64 },
        .{ .name = "n", .ty = .u32 },
        .{ .name = "flag", .ty = .u8 },
        .{ .name = "eps", .ty = .f32 },
        .{ .name = "arr", .ty = .u16, .array_len = 3 },
    };
    const s = StructSpec{ .name = "TestPush", .fields = &fields, .expected_size = 26 };
    const layout = try computeSpirvScalarLayout(allocator, s);
    defer allocator.free(layout);
    try std.testing.expectEqual(@as(usize, 0), layout[0].offset);
    try std.testing.expectEqual(@as(usize, 8), layout[1].offset);
    try std.testing.expectEqual(@as(usize, 12), layout[2].offset);
    try std.testing.expectEqual(@as(usize, 16), layout[3].offset);
    try std.testing.expectEqual(@as(usize, 20), layout[4].offset);
    try std.testing.expectEqual(@as(usize, 2), layout[4].array_stride);
    try std.testing.expectEqual(@as(usize, 6), layout[4].size);
    try std.testing.expectEqualStrings("OpTypeInt 32 0", FieldType.u32.spirvScalarType());
    try std.testing.expectEqualStrings("OpTypeFloat 32", FieldType.f32.spirvScalarType());
}

pub const FieldSpec = struct {
    name: []const u8,
    ty: FieldType,
    /// 1 = scalar field; >1 = fixed-size inline array (`T name[N]` / `[N]T`).
    array_len: usize = 1,
    doc: []const u8 = "",
};

pub const StructSpec = struct {
    name: []const u8,
    fields: []const FieldSpec,
    /// Explicit struct alignment override in bytes; 0 uses natural max field alignment.
    align_bytes: usize = 0,
    expected_size: usize,
    /// Repo-relative header where this ABI struct is currently declared (provenance only).
    source_header: []const u8 = "",
    doc: []const u8 = "",
};

pub const KernelEntry = struct {
    field_name: []const u8,
    symbol: []const u8,
    required: bool = true,
};

pub const BundleSpec = struct {
    module: []const u8,
    kernels: []const KernelEntry,
    /// Optional list of struct names from the package referenced by this bundle's kernels.
    structs: []const []const u8 = &.{},
};

pub const AbiPackageSpec = struct {
    name: []const u8,
    include_guard: []const u8,
    structs: []const StructSpec,
    bundles: []const BundleSpec,
};

pub const FieldLayout = struct {
    name: []const u8,
    ty: FieldType,
    array_len: usize,
    offset: usize,
    size: usize,
};

pub const StructLayout = struct {
    total_size: usize,
    natural_align: usize,
    effective_align: usize,
};

pub const SpecError = error{
    InvalidIdentifier,
    ReservedIdentifier,
    EmptyStruct,
    ZeroArrayLength,
    DuplicateField,
    InvalidAlignment,
    AlignmentBelowNatural,
    SizeMismatch,
    EmptyBundle,
    DuplicateKernelField,
    DuplicateKernelSymbol,
    DuplicateStructName,
    DuplicateBundleModule,
    DuplicateZigDeclaration,
    UnknownBundleStruct,
    OutOfMemory,
};

pub fn isValidIdent(name: []const u8) bool {
    if (name.len == 0) return false;
    if (!(std.ascii.isAlphabetic(name[0]) or name[0] == '_')) return false;
    for (name[1..]) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_')) return false;
    }
    return true;
}

/// Keywords reserved across Zig, C11/C++17/HIP, and Metal MSL targets.
/// Rejecting these up front ensures every emitted target parses cleanly.
const RESERVED_KEYWORDS = [_][]const u8{
    // Zig keywords and builtin primitives that shadow or fail to parse.
    "addrspace",   "align",        "allowzero",    "and",       "anyerror",   "anyframe",      "anyopaque",        "anytype",
    "asm",         "async",        "await",        "bool",      "break",      "callconv",      "catch",            "comptime",
    "const",       "continue",     "defer",        "else",      "enum",       "errdefer",      "error",            "export",
    "extern",      "false",        "fn",           "for",       "if",         "inline",        "linksection",      "noalias",
    "noinline",    "noreturn",     "nosuspend",    "null",      "opaque",     "or",            "orelse",           "packed",
    "pub",         "resume",       "return",       "struct",    "suspend",    "switch",        "test",             "threadlocal",
    "true",        "try",          "type",         "undefined", "union",      "unreachable",   "usingnamespace",   "var",
    "volatile",    "while",
    // C11 / C23 / C++17 / C++20 / HIP keywords (excluding duplicates already listed above).
           "_Alignas",     "_Alignof",  "_Atomic",    "_BitInt",       "_Bool",            "_Complex",
    "_Decimal128", "_Decimal32",   "_Decimal64",   "_Generic",  "_Imaginary", "_Noreturn",     "_Static_assert",   "_Thread_local",
    "alignas",     "alignof",      "and_eq",       "auto",      "bitand",     "bitor",         "case",             "char",
    "char8_t",     "char16_t",     "char32_t",     "class",     "co_await",   "co_return",     "co_yield",         "compl",
    "concept",     "const_cast",   "consteval",    "constexpr", "constinit",  "decltype",      "default",          "delete",
    "do",          "double",       "dynamic_cast", "explicit",  "float",      "friend",        "goto",             "int",
    "long",        "mutable",      "namespace",    "new",       "noexcept",   "not",           "not_eq",           "nullptr",
    "operator",    "or_eq",        "private",      "protected", "public",     "register",      "reinterpret_cast", "requires",
    "restrict",    "short",        "signed",       "sizeof",    "static",     "static_assert", "static_cast",      "template",
    "this",        "thread_local", "throw",        "typedef",   "typeid",     "typename",      "typeof",           "typeof_unqual",
    "unsigned",    "using",        "virtual",      "void",      "wchar_t",    "xor",           "xor_eq",
    // Metal MSL keywords / address-space & entry qualifiers.
              "bfloat",
    "buffer",      "constant",     "device",       "fragment",  "half",       "kernel",        "mesh",             "metal",
    "object",      "object_data",  "ray_data",     "sampler",   "texture",    "thread",        "threadgroup",      "threadgroup_imageblock",
    "vertex",      "visible",
};

pub fn isReservedKeyword(name: []const u8) bool {
    for (RESERVED_KEYWORDS) |kw| {
        if (std.mem.eql(u8, name, kw)) return true;
    }
    return false;
}

pub fn validateIdent(name: []const u8) SpecError!void {
    if (!isValidIdent(name)) return error.InvalidIdentifier;
    if (isReservedKeyword(name)) return error.ReservedIdentifier;
}

/// Returns true iff `a` and `b` normalize to the same PascalCase identifier
/// under `writeSnakeToPascal` (e.g. `"foo"` vs `"Foo"`, `"foo_bar"` vs `"fooBar"`).
pub fn pascalNamesEqual(a: []const u8, b: []const u8) bool {
    var ia: usize = 0;
    var ib: usize = 0;
    var cap_a = true;
    var cap_b = true;
    while (true) {
        while (ia < a.len and a[ia] == '_') : (ia += 1) cap_a = true;
        while (ib < b.len and b[ib] == '_') : (ib += 1) cap_b = true;
        if (ia == a.len and ib == b.len) return true;
        if (ia == a.len or ib == b.len) return false;
        const ca = if (cap_a) std.ascii.toUpper(a[ia]) else a[ia];
        const cb = if (cap_b) std.ascii.toUpper(b[ib]) else b[ib];
        if (ca != cb) return false;
        cap_a = false;
        cap_b = false;
        ia += 1;
        ib += 1;
    }
}

/// Top-level declarations unconditionally emitted by `abi_emit.emitZigSource`.
pub const EMITTED_ZIG_METADATA_NAMES = [_][]const u8{
    "KernelEntryMeta",
    "BundleMeta",
    "ALL_BUNDLES",
};

pub fn isEmittedZigMetadataName(name: []const u8) bool {
    for (EMITTED_ZIG_METADATA_NAMES) |reserved| {
        if (std.mem.eql(u8, name, reserved)) return true;
    }
    return false;
}

/// Returns true iff `ident` equals the emitted Zig bundle constant name `<Pascal(module)>Bundle`.
pub fn bundleConstMatchesName(module: []const u8, ident: []const u8) bool {
    const suffix = "Bundle";
    if (ident.len < suffix.len) return false;
    if (!std.mem.endsWith(u8, ident, suffix)) return false;
    return pascalNamesEqual(module, ident[0 .. ident.len - suffix.len]);
}

pub fn alignUp(val: usize, alignment: usize) usize {
    return (val + alignment - 1) & ~(alignment - 1);
}

fn isPowerOfTwo(v: usize) bool {
    return v != 0 and (v & (v - 1)) == 0;
}

/// Validates a `StructSpec` and returns its exact C / Metal / Zig `extern struct`
/// layout geometry. Fails on invalid identifiers, duplicate fields, invalid
/// alignment overrides, or `total_size != spec.expected_size`.
pub fn computeStructLayout(spec: StructSpec) SpecError!StructLayout {
    try validateIdent(spec.name);
    if (spec.fields.len == 0) return error.EmptyStruct;

    var offset: usize = 0;
    var natural_align: usize = 1;

    for (spec.fields, 0..) |f, i| {
        try validateIdent(f.name);
        if (f.array_len == 0) return error.ZeroArrayLength;
        for (spec.fields[0..i]) |prev| {
            if (std.mem.eql(u8, prev.name, f.name)) return error.DuplicateField;
        }
        const f_align = f.ty.alignBytes();
        const f_size = std.math.mul(usize, f.ty.sizeBytes(), f.array_len) catch return error.SizeMismatch;
        offset = alignUp(offset, f_align);
        offset = std.math.add(usize, offset, f_size) catch return error.SizeMismatch;
        if (f_align > natural_align) natural_align = f_align;
    }

    const eff_align = if (spec.align_bytes == 0) blk: {
        break :blk natural_align;
    } else blk: {
        if (!isPowerOfTwo(spec.align_bytes)) return error.InvalidAlignment;
        if (spec.align_bytes < natural_align) return error.AlignmentBelowNatural;
        break :blk spec.align_bytes;
    };

    const total_size = alignUp(offset, eff_align);
    if (total_size != spec.expected_size) return error.SizeMismatch;

    return .{
        .total_size = total_size,
        .natural_align = natural_align,
        .effective_align = eff_align,
    };
}

/// Computes per-field offsets into a caller-allocated slice of length `spec.fields.len`.
pub fn computeFieldLayouts(spec: StructSpec, out: []FieldLayout) SpecError!StructLayout {
    const layout = try computeStructLayout(spec);
    std.debug.assert(out.len >= spec.fields.len);

    var offset: usize = 0;
    for (spec.fields, 0..) |f, i| {
        const f_align = f.ty.alignBytes();
        const f_size = f.ty.sizeBytes() * f.array_len;
        offset = alignUp(offset, f_align);
        out[i] = .{
            .name = f.name,
            .ty = f.ty,
            .array_len = f.array_len,
            .offset = offset,
            .size = f_size,
        };
        offset += f_size;
    }
    return layout;
}

pub fn validateBundle(bundle: BundleSpec) SpecError!void {
    try validateIdent(bundle.module);
    if (bundle.kernels.len == 0) return error.EmptyBundle;

    for (bundle.kernels, 0..) |k, i| {
        try validateIdent(k.field_name);
        try validateIdent(k.symbol);
        for (bundle.kernels[0..i]) |prev| {
            if (std.mem.eql(u8, prev.field_name, k.field_name)) return error.DuplicateKernelField;
            if (std.mem.eql(u8, prev.symbol, k.symbol)) return error.DuplicateKernelSymbol;
        }
    }
}

pub fn validatePackage(pkg: AbiPackageSpec) SpecError!void {
    try validateIdent(pkg.name);
    try validateIdent(pkg.include_guard);

    for (pkg.structs, 0..) |s, i| {
        _ = try computeStructLayout(s);
        if (isEmittedZigMetadataName(s.name)) return error.DuplicateZigDeclaration;
        for (pkg.structs[0..i]) |prev| {
            if (std.mem.eql(u8, prev.name, s.name)) return error.DuplicateStructName;
        }
    }

    for (pkg.bundles, 0..) |b, i| {
        try validateBundle(b);
        for (EMITTED_ZIG_METADATA_NAMES) |meta_name| {
            if (bundleConstMatchesName(b.module, meta_name)) return error.DuplicateZigDeclaration;
        }
        for (pkg.structs) |s| {
            if (bundleConstMatchesName(b.module, s.name)) return error.DuplicateZigDeclaration;
        }
        for (pkg.bundles[0..i]) |prev| {
            if (std.mem.eql(u8, prev.module, b.module) or pascalNamesEqual(prev.module, b.module)) {
                return error.DuplicateBundleModule;
            }
        }
        for (b.structs) |sname| {
            var found = false;
            for (pkg.structs) |s| {
                if (std.mem.eql(u8, s.name, sname)) {
                    found = true;
                    break;
                }
            }
            if (!found) return error.UnknownBundleStruct;
        }
    }
}

pub fn comptimeValidatePackage(comptime pkg: AbiPackageSpec) void {
    @setEvalBranchQuota(400_000);
    validatePackage(pkg) catch |err| {
        @compileError("Invalid AbiPackageSpec '" ++ pkg.name ++ "': " ++ @errorName(err));
    };
}

// ===========================================================================
// Pilot specs matching real existing HIX2 ABI headers on origin/main
// (verified against abi/common/*.h and kernels/hip/common/hix2_kir_grammar_mask.h)
// ===========================================================================

pub const PILOT_STRUCTS = [_]StructSpec{
    .{
        .name = "Hix2PingArgs",
        .source_header = "abi/common/hix2_common_abi.h",
        .doc = "doorbell_ping kernel arguments",
        .expected_size = 16,
        .fields = &.{
            .{ .name = "out_va", .ty = .u64 },
            .{ .name = "val", .ty = .u64 },
        },
    },
    .{
        .name = "Hix2BlitCopyArgs",
        .source_header = "abi/common/hix2_common_abi.h",
        .doc = "single-range DMA/compute blit copy arguments",
        .expected_size = 24,
        .fields = &.{
            .{ .name = "dst_va", .ty = .u64 },
            .{ .name = "src_va", .ty = .u64 },
            .{ .name = "nbytes", .ty = .u64 },
        },
    },
    .{
        .name = "Hix2BlitDesc",
        .source_header = "abi/common/hix2_common_abi.h",
        .doc = "batched blit copy descriptor entry",
        .expected_size = 32,
        .fields = &.{
            .{ .name = "dst_va", .ty = .u64 },
            .{ .name = "src_va", .ty = .u64 },
            .{ .name = "nbytes", .ty = .u64 },
            .{ .name = "flags", .ty = .u64 },
        },
    },
    .{
        .name = "Hix2BlitBatchArgs",
        .source_header = "abi/common/hix2_common_abi.h",
        .doc = "batched blit copy launch arguments",
        .expected_size = 24,
        .fields = &.{
            .{ .name = "descs_va", .ty = .u64 },
            .{ .name = "count_va", .ty = .u64 },
            .{ .name = "max_descs", .ty = .u32 },
            .{ .name = "pad", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2AqlChainTicket",
        .source_header = "abi/common/hix2_common_abi.h",
        .doc = "intra-graph AQL chain ticket",
        .expected_size = 24,
        .fields = &.{
            .{ .name = "counter_va", .ty = .u64 },
            .{ .name = "wait_target", .ty = .u64 },
            .{ .name = "flags", .ty = .u32 },
            .{ .name = "pad", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2MetalVisionPrepArgs",
        .source_header = "abi/common/hix2_common_abi.h",
        .doc = "Metal vision preprocessing arguments (exercises inline fixed arrays)",
        .expected_size = 64,
        .fields = &.{
            .{ .name = "dst_va", .ty = .u64 },
            .{ .name = "src_w", .ty = .u32 },
            .{ .name = "src_h", .ty = .u32 },
            .{ .name = "dst_w", .ty = .u32 },
            .{ .name = "dst_h", .ty = .u32 },
            .{ .name = "pixel_format", .ty = .u32 },
            .{ .name = "t_mode", .ty = .u32 },
            .{ .name = "filter_mode", .ty = .u32 },
            .{ .name = "pad0", .ty = .u32 },
            .{ .name = "mean", .ty = .f32, .array_len = 3 },
            .{ .name = "inv_std", .ty = .f32, .array_len = 3 },
        },
    },
    .{
        .name = "Hix2GrammarMaskArgs",
        .source_header = "kernels/hip/common/hix2_kir_grammar_mask.h",
        .doc = "fused in-place GPU vocabulary bitmask arguments",
        .expected_size = 40,
        .fields = &.{
            .{ .name = "logits_va", .ty = .u64 },
            .{ .name = "bitmask_va", .ty = .u64 },
            .{ .name = "m_rows", .ty = .u32 },
            .{ .name = "vocab_size", .ty = .u32 },
            .{ .name = "logits_stride", .ty = .u32 },
            .{ .name = "mask_stride_u32", .ty = .u32 },
            .{ .name = "mask_enabled", .ty = .u32 },
            .{ .name = "pad", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2SpecVerifyDecision",
        .source_header = "abi/common/hix2_spec_abi.h",
        .doc = "pinned 16-byte GPU speculative verify decision",
        .expected_size = 16,
        .fields = &.{
            .{ .name = "n_accepted", .ty = .u32 },
            .{ .name = "bonus_or_fix_tok", .ty = .u32 },
            .{ .name = "commit_bank_idx", .ty = .u32 },
            .{ .name = "flags", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Fq4Desc",
        .source_header = "abi/common/hix2_fq4_abi.h",
        .doc = "fractional_q4 (fq4) quantized weight descriptor",
        .expected_size = 40,
        .fields = &.{
            .{ .name = "packed_va", .ty = .u64 },
            .{ .name = "scale_va", .ty = .u64 },
            .{ .name = "offset_va", .ty = .u64 },
            .{ .name = "n_rows", .ty = .u32 },
            .{ .name = "k_cols", .ty = .u32 },
            .{ .name = "group_size", .ty = .u32 },
            .{ .name = "layout", .ty = .u32 },
        },
    },
};

pub const PILOT_BUNDLES = [_]BundleSpec{
    .{
        .module = "doorbell_ping",
        .structs = &.{"Hix2PingArgs"},
        .kernels = &.{
            .{ .field_name = "ping", .symbol = "hix2_doorbell_ping", .required = true },
        },
    },
    .{
        .module = "blit_copy",
        .structs = &.{ "Hix2BlitCopyArgs", "Hix2BlitDesc", "Hix2BlitBatchArgs" },
        .kernels = &.{
            .{ .field_name = "copy", .symbol = "hix2_blit_copy", .required = true },
            .{ .field_name = "batch", .symbol = "hix2_blit_batch", .required = false },
        },
    },
    .{
        .module = "grammar_mask",
        .structs = &.{"Hix2GrammarMaskArgs"},
        .kernels = &.{
            .{ .field_name = "mask_f32", .symbol = "hix2_grammar_mask_f32", .required = true },
            .{ .field_name = "mask_f16", .symbol = "hix2_grammar_mask_f16", .required = true },
        },
    },
    .{
        .module = "vision_media",
        .structs = &.{"Hix2MetalVisionPrepArgs"},
        .kernels = &.{
            .{ .field_name = "media_to_lfm3_patches", .symbol = "hix2_metal_media_to_lfm3_patches", .required = true },
            .{ .field_name = "media_to_rgb_u8", .symbol = "hix2_metal_media_to_rgb_u8", .required = true },
        },
    },
};

pub const PILOT_PACKAGE = AbiPackageSpec{
    .name = "pilot_abi",
    .include_guard = "HIX2_KIR_PILOT_ABI_H",
    .structs = &PILOT_STRUCTS,
    .bundles = &PILOT_BUNDLES,
};

// ===========================================================================
// Hy4.1-Flash-INT4 + DFly2.1 ABI package (100% HIX2-KIR)
// ===========================================================================

pub const HY41_STRUCTS = [_]StructSpec{
    .{
        .name = "Hix2Hy41Fp8B128Args",
        .expected_size = 64,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "FP8 E4M3FN 128x128 block-scaled GEMV/GEMM and DFly2.1 private LM head.",
        .fields = &.{
            .{ .name = "w_e4m3_va", .ty = .u64 },
            .{ .name = "w_scale_bf16_va", .ty = .u64 },
            .{ .name = "x_f16_va", .ty = .u64 },
            .{ .name = "out_va", .ty = .u64 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "n_out", .ty = .u32 },
            .{ .name = "k_in", .ty = .u32 },
            .{ .name = "out_row_offset", .ty = .u32 },
            .{ .name = "out_is_f32", .ty = .u32 },
            .{ .name = "x_is_bf16", .ty = .u32 },
            .{ .name = "out_stride", .ty = .u32 },
            .{ .name = "pad", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Hy41I4G128Args",
        .expected_size = 72,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "compressed-tensors pack-quantized INT4 group-128 (sym zp=8) GEMV/MoE/LC args.",
        .fields = &.{
            .{ .name = "w_packed_va", .ty = .u64 },
            .{ .name = "w_scale_bf16_va", .ty = .u64 },
            .{ .name = "x_va", .ty = .u64 },
            .{ .name = "out_va", .ty = .u64 },
            .{ .name = "topk_idx_va", .ty = .u64 },
            .{ .name = "topk_weight_va", .ty = .u64 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "n_out", .ty = .u32 },
            .{ .name = "k_in", .ty = .u32 },
            .{ .name = "top_k", .ty = .u32 },
            .{ .name = "ep_expert_start", .ty = .u32 },
            .{ .name = "ep_expert_count", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Hy41MoeRouterArgs",
        .expected_size = 64,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "FP32 sigmoid LatentMoE router with e_score_correction_bias and top-16.",
        .fields = &.{
            .{ .name = "x_va", .ty = .u64 },
            .{ .name = "w_bf16_va", .ty = .u64 },
            .{ .name = "bias_f32_va", .ty = .u64 },
            .{ .name = "out_idx_va", .ty = .u64 },
            .{ .name = "out_w_va", .ty = .u64 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "n_experts", .ty = .u32 },
            .{ .name = "hidden", .ty = .u32 },
            .{ .name = "top_k", .ty = .u32 },
            .{ .name = "scaling_factor", .ty = .f32 },
            .{ .name = "norm_topk", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Hy41IhcArgs",
        .expected_size = 72,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "Identity Hyper-Connections (iHC, no Sinkhorn) pre/post/head collapse args.",
        .fields = &.{
            .{ .name = "streams_va", .ty = .u64 },
            .{ .name = "fn_f32_va", .ty = .u64 },
            .{ .name = "base_f32_va", .ty = .u64 },
            .{ .name = "scale_f32_va", .ty = .u64 },
            .{ .name = "out_va", .ty = .u64 },
            .{ .name = "post_f32_va", .ty = .u64 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "hc_mult", .ty = .u32 },
            .{ .name = "hidden", .ty = .u32 },
            .{ .name = "rms_eps", .ty = .f32 },
            .{ .name = "hc_eps", .ty = .f32 },
            .{ .name = "hc_magnitude", .ty = .f32 },
        },
    },
    .{
        .name = "Hix2Hy41MropeArgs",
        .expected_size = 48,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "Interleaved 3D MRoPE on trailing 64 dims (mrope_section=[12,10,10]).",
        .fields = &.{
            .{ .name = "x_va", .ty = .u64 },
            .{ .name = "pos3d_i32_va", .ty = .u64 },
            .{ .name = "inv_freq_f32_va", .ty = .u64 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "n_heads", .ty = .u32 },
            .{ .name = "head_dim", .ty = .u32 },
            .{ .name = "rope_dim", .ty = .u32 },
            .{ .name = "sec_h", .ty = .u32 },
            .{ .name = "sec_w", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Hy41MlaArgs",
        .expected_size = 128,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "Gated MLA absorbed Q/V, learnable sink LSE, sparse top-k or SWA-512 ring (ring_start = physical slot of logical key 0 when is_ring=1; FP16 or INT8+FP16 scale).",
        .fields = &.{
            .{ .name = "q_abs_va", .ty = .u64 },
            .{ .name = "q_nope_va", .ty = .u64 },
            .{ .name = "q_rope_va", .ty = .u64 },
            .{ .name = "kv_cache_va", .ty = .u64 },
            .{ .name = "kv_b_va", .ty = .u64 },
            .{ .name = "indices_i32_va", .ty = .u64 },
            .{ .name = "sink_f32_va", .ty = .u64 },
            .{ .name = "gate_va", .ty = .u64 },
            .{ .name = "out_va", .ty = .u64 },
            .{ .name = "kv_scale_va", .ty = .u64 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "n_heads", .ty = .u32 },
            .{ .name = "k_len", .ty = .u32 },
            .{ .name = "kv_lora", .ty = .u32 },
            .{ .name = "qk_nope", .ty = .u32 },
            .{ .name = "qk_rope", .ty = .u32 },
            .{ .name = "v_dim", .ty = .u32 },
            .{ .name = "scale", .ty = .f32 },
            .{ .name = "is_ring", .ty = .u32 },
            .{ .name = "ring_start", .ty = .u32 },
            .{ .name = "kv_is_int8", .ty = .u32 },
            .{ .name = "pad0", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Hy41MlaSplitArgs",
        .expected_size = 144,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "Multi-CTA split-K arguments for Gated MLA decode attention (matches Hix2Hy41MlaArgs layout plus partial_va/n_splits).",
        .fields = &.{
            .{ .name = "q_abs_va", .ty = .u64 },
            .{ .name = "q_nope_va", .ty = .u64 },
            .{ .name = "q_rope_va", .ty = .u64 },
            .{ .name = "kv_cache_va", .ty = .u64 },
            .{ .name = "kv_b_va", .ty = .u64 },
            .{ .name = "indices_i32_va", .ty = .u64 },
            .{ .name = "sink_f32_va", .ty = .u64 },
            .{ .name = "gate_va", .ty = .u64 },
            .{ .name = "out_va", .ty = .u64 },
            .{ .name = "kv_scale_va", .ty = .u64 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "n_heads", .ty = .u32 },
            .{ .name = "k_len", .ty = .u32 },
            .{ .name = "kv_lora", .ty = .u32 },
            .{ .name = "qk_nope", .ty = .u32 },
            .{ .name = "qk_rope", .ty = .u32 },
            .{ .name = "v_dim", .ty = .u32 },
            .{ .name = "scale", .ty = .f32 },
            .{ .name = "is_ring", .ty = .u32 },
            .{ .name = "ring_start", .ty = .u32 },
            .{ .name = "kv_is_int8", .ty = .u32 },
            .{ .name = "pad0", .ty = .u32 },
            .{ .name = "partial_va", .ty = .u64 },
            .{ .name = "n_splits", .ty = .u32 },
            .{ .name = "pad1", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Hy41RmsNormArgs",
        .expected_size = 40,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "Configurable-eps FP32-accum RMSNorm (1e-5 backbone / FLT_EPSILON Engram).",
        .fields = &.{
            .{ .name = "x_va", .ty = .u64 },
            .{ .name = "w_va", .ty = .u64 },
            .{ .name = "out_va", .ty = .u64 },
            .{ .name = "n_rows", .ty = .u32 },
            .{ .name = "dim", .ty = .u32 },
            .{ .name = "eps", .ty = .f32 },
            .{ .name = "io_is_bf16", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Hy41IndexerArgs",
        .expected_size = 112,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "Compressed Indexer (r=4, FP32 gated pool, 16-head ReLU score, group top-k).",
        .fields = &.{
            .{ .name = "token_k_va", .ty = .u64 },
            .{ .name = "val_proj_f32_va", .ty = .u64 },
            .{ .name = "gate_proj_f32_va", .ty = .u64 },
            .{ .name = "ape_f32_va", .ty = .u64 },
            .{ .name = "key_norm_f32_va", .ty = .u64 },
            .{ .name = "q_idx_va", .ty = .u64 },
            .{ .name = "k_grp_va", .ty = .u64 },
            .{ .name = "head_w_va", .ty = .u64 },
            .{ .name = "scores_f32_va", .ty = .u64 },
            .{ .name = "out_idx_i32_va", .ty = .u64 },
            .{ .name = "n_groups", .ty = .u32 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "n_heads", .ty = .u32 },
            .{ .name = "head_dim", .ty = .u32 },
            .{ .name = "compress_ratio", .ty = .u32 },
            .{ .name = "group_topk", .ty = .u32 },
            .{ .name = "eps", .ty = .f32 },
            .{ .name = "query_pos_base", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Hy41EngramArgs",
        .expected_size = 104,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "Engram per-head RMSNorm and gated hyper-connection residual update (FLT_EPSILON).",
        .fields = &.{
            .{ .name = "hidden_va", .ty = .u64 },
            .{ .name = "rows_va", .ty = .u64 },
            .{ .name = "proj_va", .ty = .u64 },
            .{ .name = "hashes_i32_va", .ty = .u64 },
            .{ .name = "norm_w_va", .ty = .u64 },
            .{ .name = "q_norm_w_va", .ty = .u64 },
            .{ .name = "pre_gamma_va", .ty = .u64 },
            .{ .name = "hc_scales_va", .ty = .u64 },
            .{ .name = "out_va", .ty = .u64 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "hc_mult", .ty = .u32 },
            .{ .name = "dim", .ty = .u32 },
            .{ .name = "n_heads", .ty = .u32 },
            .{ .name = "head_dim", .ty = .u32 },
            .{ .name = "eps", .ty = .f32 },
            .{ .name = "n_hash_cols", .ty = .u32 },
            .{ .name = "pad0", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Hy41DflyFuseArgs",
        .expected_size = 64,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "DFly2.1 fuse012 MTP anchor fusion and confidence head projection.",
        .fields = &.{
            .{ .name = "blocks_va", .ty = .u64 },
            .{ .name = "fused_va", .ty = .u64 },
            .{ .name = "gate0_va", .ty = .u64 },
            .{ .name = "gate1_va", .ty = .u64 },
            .{ .name = "gate2_va", .ty = .u64 },
            .{ .name = "out_va", .ty = .u64 },
            .{ .name = "batch_size", .ty = .u32 },
            .{ .name = "block_size", .ty = .u32 },
            .{ .name = "hidden", .ty = .u32 },
            .{ .name = "bias_f32", .ty = .f32 },
        },
    },
    .{
        .name = "Hix2Hy41DflyLcArgs",
        .expected_size = 88,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "DFly2.1 INT4 g128 logit_correction (split hidden/embed, slot_scale[7], vocab delta).",
        .fields = &.{
            .{ .name = "h_va", .ty = .u64 },
            .{ .name = "e_va", .ty = .u64 },
            .{ .name = "w_packed_va", .ty = .u64 },
            .{ .name = "w_scale_bf16_va", .ty = .u64 },
            .{ .name = "slot_scale_va", .ty = .u64 },
            .{ .name = "low_va", .ty = .u64 },
            .{ .name = "logits_va", .ty = .u64 },
            .{ .name = "batch_size", .ty = .u32 },
            .{ .name = "in_dim", .ty = .u32 },
            .{ .name = "out_dim", .ty = .u32 },
            .{ .name = "rank", .ty = .u32 },
            .{ .name = "slot_id", .ty = .u32 },
            .{ .name = "out_row_offset", .ty = .u32 },
            .{ .name = "out_stride", .ty = .u32 },
            .{ .name = "pad", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Hy41DenseArgs",
        .expected_size = 72,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "Unquantized BF16 GEMV (optional bias), embed gather, plain SwiGLU, residual add.",
        .fields = &.{
            .{ .name = "x_va", .ty = .u64 },
            .{ .name = "w_va", .ty = .u64 },
            .{ .name = "bias_va", .ty = .u64 },
            .{ .name = "out_va", .ty = .u64 },
            .{ .name = "aux_va", .ty = .u64 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "n_out", .ty = .u32 },
            .{ .name = "k_in", .ty = .u32 },
            .{ .name = "out_row_offset", .ty = .u32 },
            .{ .name = "flags", .ty = .u32 },
            .{ .name = "aux_u32", .ty = .u32 },
            .{ .name = "out_stride", .ty = .u32 },
            .{ .name = "pad", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Hy41KvStoreArgs",
        .expected_size = 56,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "Store latent KV [kv_lora + qk_rope] into linear or SWA ring (FP16 or INT8).",
        .fields = &.{
            .{ .name = "kv_in_va", .ty = .u64 },
            .{ .name = "k_rope_va", .ty = .u64 },
            .{ .name = "cache_va", .ty = .u64 },
            .{ .name = "scale_va", .ty = .u64 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "slot_base", .ty = .u32 },
            .{ .name = "kv_lora", .ty = .u32 },
            .{ .name = "qk_rope", .ty = .u32 },
            .{ .name = "ring_cap", .ty = .u32 },
            .{ .name = "is_int8", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Hy41ArgmaxArgs",
        .expected_size = 40,
        .source_header = "abi/hy41/hix2_hy41_abi.h",
        .doc = "TP-vocab-shard FP32 greedy argmax returning (max_val, global_idx).",
        .fields = &.{
            .{ .name = "logits_va", .ty = .u64 },
            .{ .name = "out_val_va", .ty = .u64 },
            .{ .name = "out_idx_va", .ty = .u64 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "n_vocab", .ty = .u32 },
            .{ .name = "row_offset", .ty = .u32 },
            .{ .name = "pad0", .ty = .u32 },
        },
    },
};

pub const HY41_BUNDLES = [_]BundleSpec{
    .{
        .module = "hy41_fp8_b128",
        .structs = &.{"Hix2Hy41Fp8B128Args"},
        .kernels = &.{
            .{ .field_name = "gemv", .symbol = "hix2_hy41_fp8_b128_gemv", .required = true },
            .{ .field_name = "gemm", .symbol = "hix2_hy41_fp8_b128_gemm", .required = true },
            .{ .field_name = "gemm_bm64n64", .symbol = "hix2_hy41_fp8_b128_gemm_bm64n64", .required = true },
            .{ .field_name = "lmhead", .symbol = "hix2_hy41_fp8_b128_lmhead", .required = true },
        },
    },
    .{
        .module = "hy41_i4_g128",
        .structs = &.{ "Hix2Hy41I4G128Args", "Hix2Hy41MoeRouterArgs" },
        .kernels = &.{
            .{ .field_name = "gemv", .symbol = "hix2_hy41_i4_g128_gemv", .required = true },
            .{ .field_name = "moe_gate_up_swiglu", .symbol = "hix2_hy41_i4_g128_moe_gate_up_swiglu", .required = true },
            .{ .field_name = "moe_down_accum", .symbol = "hix2_hy41_i4_g128_moe_down_accum", .required = true },
            .{ .field_name = "moe_group_local", .symbol = "hix2_hy41_moe_group_local", .required = true },
            .{ .field_name = "moe_gate_up_grouped", .symbol = "hix2_hy41_i4_g128_moe_gate_up_grouped", .required = true },
            .{ .field_name = "moe_down_grouped", .symbol = "hix2_hy41_i4_g128_moe_down_grouped", .required = true },
            .{ .field_name = "moe_down_reduce", .symbol = "hix2_hy41_i4_g128_moe_down_reduce", .required = true },
            .{ .field_name = "moe_router_topk16", .symbol = "hix2_hy41_moe_router_topk16", .required = true },
            .{ .field_name = "i4_quant_x_g128", .symbol = "hix2_hy41_i4_quant_x_g128", .required = true },
            .{ .field_name = "moe_gate_up_sdot4", .symbol = "hix2_hy41_i4_g128_moe_gate_up_sdot4", .required = true },
            .{ .field_name = "moe_down_sdot4", .symbol = "hix2_hy41_i4_g128_moe_down_sdot4", .required = true },
        },
    },
    .{
        .module = "hy41_ihc",
        .structs = &.{"Hix2Hy41IhcArgs"},
        .kernels = &.{
            .{ .field_name = "pre_mix", .symbol = "hix2_hy41_ihc_pre_mix", .required = true },
            .{ .field_name = "post_add", .symbol = "hix2_hy41_ihc_post_add", .required = true },
            .{ .field_name = "head_collapse", .symbol = "hix2_hy41_ihc_head_collapse", .required = true },
        },
    },
    .{
        .module = "hy41_mla",
        .structs = &.{ "Hix2Hy41MropeArgs", "Hix2Hy41MlaArgs", "Hix2Hy41MlaSplitArgs", "Hix2Hy41RmsNormArgs" },
        .kernels = &.{
            .{ .field_name = "mrope_tail64", .symbol = "hix2_hy41_mrope_interleaved_tail64", .required = true },
            .{ .field_name = "absorb_q", .symbol = "hix2_hy41_mla_absorb_q", .required = true },
            .{ .field_name = "sparse_attn", .symbol = "hix2_hy41_mla_sparse_attn", .required = true },
            .{ .field_name = "sparse_attn_split", .symbol = "hix2_hy41_mla_sparse_attn_split", .required = false },
            .{ .field_name = "sparse_attn_reduce", .symbol = "hix2_hy41_mla_sparse_attn_reduce", .required = false },
            .{ .field_name = "proj_gate", .symbol = "hix2_hy41_mla_proj_gate", .required = true },
            .{ .field_name = "absorb_q_bm64n64", .symbol = "hix2_hy41_mla_absorb_q_bm64n64", .required = true },
            .{ .field_name = "proj_gate_bm64n64", .symbol = "hix2_hy41_mla_proj_gate_bm64n64", .required = true },
            .{ .field_name = "swa_attn_bm8_i8", .symbol = "hix2_hy41_mla_swa_attn_bm8_i8", .required = true },
            .{ .field_name = "swa_prep_q_i8", .symbol = "hix2_hy41_mla_swa_prep_q_i8", .required = true },
            .{ .field_name = "swa_prep_kv_i8", .symbol = "hix2_hy41_mla_swa_prep_kv_i8", .required = true },
            .{ .field_name = "swa_qk_sdot4", .symbol = "hix2_hy41_mla_swa_qk_sdot4", .required = true },
            .{ .field_name = "swa_softmax_p8", .symbol = "hix2_hy41_mla_swa_softmax_p8", .required = true },
            .{ .field_name = "swa_pv_sdot4", .symbol = "hix2_hy41_mla_swa_pv_sdot4", .required = true },
            .{ .field_name = "sparse_attn_h8_i8", .symbol = "hix2_hy41_mla_sparse_attn_h8_i8", .required = true },
            .{ .field_name = "rmsnorm", .symbol = "hix2_hy41_rmsnorm", .required = true },
        },
    },
    .{
        .module = "hy41_indexer",
        .structs = &.{"Hix2Hy41IndexerArgs"},
        .kernels = &.{
            .{ .field_name = "pool_gated", .symbol = "hix2_hy41_indexer_pool_gated", .required = true },
            .{ .field_name = "score_16h", .symbol = "hix2_hy41_indexer_score_16h", .required = true },
            .{ .field_name = "score_16h_bm16", .symbol = "hix2_hy41_indexer_score_16h_bm16", .required = true },
            .{ .field_name = "select_groups", .symbol = "hix2_hy41_indexer_select_groups", .required = true },
        },
    },
    .{
        .module = "hy41_engram",
        .structs = &.{"Hix2Hy41EngramArgs"},
        .kernels = &.{
            .{ .field_name = "head_norm_f32", .symbol = "hix2_hy41_engram_head_norm_f32", .required = true },
            .{ .field_name = "gated_update", .symbol = "hix2_hy41_engram_gated_update", .required = true },
            .{ .field_name = "bcast4_u4", .symbol = "hix2_hy41_engram_bcast4_u4", .required = true },
        },
    },
    .{
        .module = "hy41_dfly21",
        .structs = &.{ "Hix2Hy41DflyFuseArgs", "Hix2Hy41DflyLcArgs" },
        .kernels = &.{
            .{ .field_name = "fuse012", .symbol = "hix2_hy41_dfly_fuse012", .required = true },
            .{ .field_name = "lc_swiglu_i4", .symbol = "hix2_hy41_dfly_lc_swiglu_i4", .required = true },
            .{ .field_name = "lc_add_logits_i4", .symbol = "hix2_hy41_dfly_lc_add_logits_i4", .required = true },
            .{ .field_name = "confidence", .symbol = "hix2_hy41_dfly_confidence", .required = true },
        },
    },
    .{
        .module = "hy41_dense",
        .structs = &.{ "Hix2Hy41DenseArgs", "Hix2Hy41KvStoreArgs", "Hix2Hy41ArgmaxArgs" },
        .kernels = &.{
            .{ .field_name = "bf16_gemv", .symbol = "hix2_hy41_bf16_gemv", .required = true },
            .{ .field_name = "bf16_gemm", .symbol = "hix2_hy41_bf16_gemm", .required = true },
            .{ .field_name = "bf16_gemm_bm64n64", .symbol = "hix2_hy41_bf16_gemm_bm64n64", .required = true },
            .{ .field_name = "embed_gather_bf16", .symbol = "hix2_hy41_embed_gather_bf16", .required = true },
            .{ .field_name = "swiglu_plain", .symbol = "hix2_hy41_swiglu_plain", .required = true },
            .{ .field_name = "add_f16", .symbol = "hix2_hy41_add_f16", .required = true },
            .{ .field_name = "kv_store", .symbol = "hix2_hy41_kv_store", .required = true },
            .{ .field_name = "argmax_f32", .symbol = "hix2_hy41_argmax_f32", .required = true },
            .{ .field_name = "split_pair_f16", .symbol = "hix2_hy41_split_pair_f16", .required = true },
        },
    },
    .{
        .module = "hy41_i8_gemm",
        .structs = &.{ "Hix2Hy41DenseArgs", "Hix2Hy41Fp8B128Args" },
        .kernels = &.{
            .{ .field_name = "quant_x_row", .symbol = "hix2_hy41_quant_x_row", .required = true },
            .{ .field_name = "quant_w_bf16_row", .symbol = "hix2_hy41_quant_w_bf16_row", .required = true },
            .{ .field_name = "quant_w_fp8_b128_row", .symbol = "hix2_hy41_quant_w_fp8_b128_row", .required = true },
            .{ .field_name = "i8_row_gemm_128x128", .symbol = "hix2_hy41_i8_row_gemm_128x128", .required = true },
        },
    },
};

pub const HY41_PACKAGE = AbiPackageSpec{
    .name = "hix2_hy41_abi",
    .include_guard = "HIX2_HY41_ABI_H",
    .structs = &HY41_STRUCTS,
    .bundles = &HY41_BUNDLES,
};

pub const QWEN4_QSA_IDX_STRUCTS = [_]StructSpec{
    .{
        .name = "Hix2Qwen4QsaIdxPrepArgs",
        .expected_size = 96,
        .source_header = "abi/qwen4/hix2_qwen4_abi.h",
        .doc = "Qwen4 QSA indexer query norm/MRoPE and compressed-key mean/norm/MRoPE args.",
        .fields = &.{
            .{ .name = "qk_idx_va", .ty = .u64 },
            .{ .name = "q_ln_w_va", .ty = .u64 },
            .{ .name = "k_ln_w_va", .ty = .u64 },
            .{ .name = "q_out_va", .ty = .u64 },
            .{ .name = "k_raw_ring_va", .ty = .u64 },
            .{ .name = "k_comp_va", .ty = .u64 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "pos_start", .ty = .u32 },
            .{ .name = "idx_n_heads", .ty = .u32 },
            .{ .name = "idx_head_dim", .ty = .u32 },
            .{ .name = "compress_ratio", .ty = .u32 },
            .{ .name = "rotary_dim", .ty = .u32 },
            .{ .name = "rope_theta", .ty = .f32 },
            .{ .name = "eps", .ty = .f32 },
            .{ .name = "mrope_pos_va", .ty = .u64 },
            .{ .name = "mrope_len", .ty = .u32 },
            .{ .name = "rope_delta", .ty = .i32 },
        },
    },
    .{
        .name = "Hix2Qwen4QsaIdxTopkArgs",
        .expected_size = 72,
        .source_header = "abi/qwen4/hix2_qwen4_abi.h",
        .doc = "Qwen4 QSA indexer ReLU dot scoring and 4-pass radix top-k selection args.",
        .fields = &.{
            .{ .name = "q_idx_va", .ty = .u64 },
            .{ .name = "k_comp_va", .ty = .u64 },
            .{ .name = "scores_scratch_va", .ty = .u64 },
            .{ .name = "sel_blocks_va", .ty = .u64 },
            .{ .name = "sel_counts_va", .ty = .u64 },
            .{ .name = "m_tokens", .ty = .u32 },
            .{ .name = "pos_start", .ty = .u32 },
            .{ .name = "seq_len_total", .ty = .u32 },
            .{ .name = "idx_n_heads", .ty = .u32 },
            .{ .name = "idx_head_dim", .ty = .u32 },
            .{ .name = "compress_ratio", .ty = .u32 },
            .{ .name = "max_sel_blocks", .ty = .u32 },
            .{ .name = "idx_scale", .ty = .f32 },
        },
    },
};

pub const QWEN4_QSA_IDX_BUNDLES = [_]BundleSpec{
    .{
        .module = "qwen4_ops",
        .structs = &.{ "Hix2Qwen4QsaIdxPrepArgs", "Hix2Qwen4QsaIdxTopkArgs" },
        .kernels = &.{
            .{ .field_name = "qsa_idx_prep", .symbol = "hix2_qwen4_qsa_idx_prep_f16", .required = true },
            .{ .field_name = "qsa_idx_ring_commit", .symbol = "hix2_qwen4_qsa_idx_ring_commit_f16", .required = true },
            .{ .field_name = "qsa_idx_topk", .symbol = "hix2_qwen4_qsa_idx_topk_f16", .required = true },
        },
    },
};

pub const QWEN4_QSA_IDX_PACKAGE = AbiPackageSpec{
    .name = "qwen4_qsa_idx_abi",
    .include_guard = "HIX2_QWEN4_QSA_IDX_ABI_H",
    .structs = &QWEN4_QSA_IDX_STRUCTS,
    .bundles = &QWEN4_QSA_IDX_BUNDLES,
};

pub const QWEN4_HI2V7_MOE_STRUCTS = [_]StructSpec{
    .{
        .name = "Hix2Hi2V7MoeExpertEntry",
        .expected_size = 32,
        .source_header = "abi/common/hix2_hi2_v7_abi.h",
        .doc = "Per-expert GPU table entry for batched/grouped HI2 v7 MoE dispatch.",
        .fields = &.{
            .{ .name = "desc_va", .ty = .u64 },
            .{ .name = "inv_col_scale_va", .ty = .u64 },
            .{ .name = "post_unrot_scale_va", .ty = .u64 },
            .{ .name = "pad0", .ty = .u64 },
        },
    },
    .{
        .name = "Hix2Qwen4Hi2V7MoeFwhtArgs",
        .expected_size = 64,
        .source_header = "abi/qwen4/hix2_qwen4_abi.h",
        .doc = "Batched HI2 v7 MoE FWHT+int8 quant args (with optional fused SwiGLU).",
        .fields = &.{
            .{ .name = "x_va", .ty = .u64 },
            .{ .name = "expert_tbl_va", .ty = .u64 },
            .{ .name = "router_ids_va", .ty = .u64 },
            .{ .name = "out_i8_va", .ty = .u64 },
            .{ .name = "out_sc_va", .ty = .u64 },
            .{ .name = "pairs", .ty = .u32 },
            .{ .name = "x_src_div", .ty = .u32 },
            .{ .name = "x_stride", .ty = .u32 },
            .{ .name = "k_cols", .ty = .u32 },
            .{ .name = "expert_mod", .ty = .u32 },
            .{ .name = "swiglu_mode", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Qwen4Hi2V7MoeGemvArgs",
        .expected_size = 80,
        .source_header = "abi/qwen4/hix2_qwen4_abi.h",
        .doc = "Batched/grouped HI2 v7 MoE GEMV args (optional fused FWHT-128 unrotation).",
        .fields = &.{
            .{ .name = "x_i8_va", .ty = .u64 },
            .{ .name = "x_sc_va", .ty = .u64 },
            .{ .name = "x_raw_va", .ty = .u64 },
            .{ .name = "expert_tbl_va", .ty = .u64 },
            .{ .name = "router_ids_va", .ty = .u64 },
            .{ .name = "out_va", .ty = .u64 },
            .{ .name = "pairs", .ty = .u32 },
            .{ .name = "x_src_div", .ty = .u32 },
            .{ .name = "out_stride", .ty = .u32 },
            .{ .name = "x_stride", .ty = .u32 },
            .{ .name = "x_raw_stride", .ty = .u32 },
            .{ .name = "expert_mod", .ty = .u32 },
            .{ .name = "flags", .ty = .u32 },
            .{ .name = "pad0", .ty = .u32 },
        },
    },
    .{
        .name = "Hix2Qwen4Hi2V7MoeGemmArgs",
        .expected_size = 96,
        .source_header = "abi/qwen4/hix2_qwen4_abi.h",
        .doc = "Token-sorted grouped HI2 v7 MoE WMMA_i8 prefill args (optional fused FWHT-128 unrotation).",
        .fields = &.{
            .{ .name = "x_i8_va", .ty = .u64 },
            .{ .name = "x_sc_va", .ty = .u64 },
            .{ .name = "x_raw_va", .ty = .u64 },
            .{ .name = "expert_tbl_va", .ty = .u64 },
            .{ .name = "sorted_ids_va", .ty = .u64 },
            .{ .name = "cta_info_va", .ty = .u64 },
            .{ .name = "num_ctas_va", .ty = .u64 },
            .{ .name = "out_va", .ty = .u64 },
            .{ .name = "pairs", .ty = .u32 },
            .{ .name = "x_src_div", .ty = .u32 },
            .{ .name = "out_stride", .ty = .u32 },
            .{ .name = "x_stride", .ty = .u32 },
            .{ .name = "x_raw_stride", .ty = .u32 },
            .{ .name = "expert_mod", .ty = .u32 },
            .{ .name = "flags", .ty = .u32 },
            .{ .name = "r_total", .ty = .u32 },
        },
    },
};

pub const QWEN4_HI2V7_MOE_BUNDLES = [_]BundleSpec{
    .{
        .module = "hi2_v7",
        .structs = &.{ "Hix2Hi2V7MoeExpertEntry", "Hix2Qwen4Hi2V7MoeFwhtArgs", "Hix2Qwen4Hi2V7MoeGemvArgs", "Hix2Qwen4Hi2V7MoeGemmArgs" },
        .kernels = &.{
            .{ .field_name = "moe_fwht_i8", .symbol = "hix2_qwen4_hi2v7_moe_fwht_i8", .required = false },
            .{ .field_name = "moe_gemv_pair", .symbol = "hix2_qwen4_hi2v7_moe_gemv_pair", .required = false },
            .{ .field_name = "moe_gemv_pair_sk4", .symbol = "hix2_qwen4_hi2v7_moe_gemv_pair_sk4", .required = false },
            .{ .field_name = "moe_gemv_pair_unrot128", .symbol = "hix2_qwen4_hi2v7_moe_gemv_pair_unrot128", .required = false },
            .{ .field_name = "moe_gemm_sorted_wmma_bm32", .symbol = "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm32", .required = false },
            .{ .field_name = "moe_gemm_sorted_wmma_bm64", .symbol = "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm64", .required = false },
            .{ .field_name = "moe_gemm_sorted_wmma_bm32_unrot128", .symbol = "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm32_unrot128", .required = false },
            .{ .field_name = "moe_gemm_sorted_wmma_bm64_unrot128", .symbol = "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm64_unrot128", .required = false },
            .{ .field_name = "moe_gemm_sorted_wmma_bm128", .symbol = "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm128", .required = false },
            .{ .field_name = "moe_gemm_sorted_wmma_bm128_unrot128", .symbol = "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm128_unrot128", .required = false },
        },
    },
};

pub const QWEN4_HI2V7_MOE_PACKAGE = AbiPackageSpec{
    .name = "qwen4_hi2v7_moe_abi",
    .include_guard = "HIX2_QWEN4_HI2V7_MOE_ABI_H",
    .structs = &QWEN4_HI2V7_MOE_STRUCTS,
    .bundles = &QWEN4_HI2V7_MOE_BUNDLES,
};

pub const DEEPSEEK41_STRUCTS = [_]StructSpec{
    .{
        .name = "Hix2Ds41SpotlightMlaArgs",
        .expected_size = 160,
        .source_header = "abi/deepseek41/hix2_dsv41_spotlight_mla_abi.h",
        .doc = "Wave32 DeepSeek-V4.1 MLA Spotlight scoring args (SWA + DSA sparse compressed KV, FP16 or INT8_G32, optional VRAM ring).",
        .fields = &.{
            .{ .name = "q_va", .ty = .u64 },
            .{ .name = "window_va", .ty = .u64 },
            .{ .name = "recent_kv_va", .ty = .u64 },
            .{ .name = "main_kv_va", .ty = .u64 },
            .{ .name = "selected_va", .ty = .u64 },
            .{ .name = "res_va", .ty = .u64 },
            .{ .name = "sink_va", .ty = .u64 },
            .{ .name = "lse_l2_va", .ty = .u64 },
            .{ .name = "head_weights_va", .ty = .u64 },
            .{ .name = "head_inv_temps_va", .ty = .u64 },
            .{ .name = "out_scores_va", .ty = .u64 },
            .{ .name = "n_heads", .ty = .u32 },
            .{ .name = "head_dim", .ty = .u32 },
            .{ .name = "rope_dim", .ty = .u32 },
            .{ .name = "window_cap", .ty = .u32 },
            .{ .name = "ratio", .ty = .u32 },
            .{ .name = "selected_k", .ty = .u32 },
            .{ .name = "selected_stride", .ty = .u32 },
            .{ .name = "n_rows", .ty = .u32 },
            .{ .name = "n_slots", .ty = .u32 },
            .{ .name = "kv_mode", .ty = .u32 },
            .{ .name = "q_m", .ty = .u32 },
            .{ .name = "q_pos_start", .ty = .u32 },
            .{ .name = "recent_pos_start", .ty = .u32 },
            .{ .name = "ctx_start", .ty = .u32 },
            .{ .name = "ctx_len", .ty = .u32 },
            .{ .name = "attn_scale", .ty = .f32 },
            .{ .name = "inv_q_total", .ty = .f32 },
            .{ .name = "pad0", .ty = .u32 },
        },
    },
};

pub const DEEPSEEK41_BUNDLES = [_]BundleSpec{
    .{
        .module = "dsv41_spotlight_mla",
        .structs = &.{"Hix2Ds41SpotlightMlaArgs"},
        .kernels = &.{
            .{ .field_name = "lse_f16", .symbol = "hix2_ds41_spotlight_mla_lse_f16", .required = true },
            .{ .field_name = "accum_f16", .symbol = "hix2_ds41_spotlight_mla_accum_f16", .required = true },
        },
    },
};

pub const DEEPSEEK41_PACKAGE = AbiPackageSpec{
    .name = "hix2_dsv41_spotlight_mla_abi",
    .include_guard = "HIX2_DSV41_SPOTLIGHT_MLA_ABI_H",
    .structs = &DEEPSEEK41_STRUCTS,
    .bundles = &DEEPSEEK41_BUNDLES,
};

comptime {
    comptimeValidatePackage(PILOT_PACKAGE);
    comptimeValidatePackage(HY41_PACKAGE);
    comptimeValidatePackage(QWEN4_QSA_IDX_PACKAGE);
    comptimeValidatePackage(QWEN4_HI2V7_MOE_PACKAGE);
    comptimeValidatePackage(DEEPSEEK41_PACKAGE);
}
