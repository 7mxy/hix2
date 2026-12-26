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
};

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
    "addrspace", "align", "allowzero", "and", "anyerror", "anyframe", "anyopaque", "anytype",
    "asm", "async", "await", "bool", "break", "callconv", "catch", "comptime", "const",
    "continue", "defer", "else", "enum", "errdefer", "error", "export", "extern", "false",
    "fn", "for", "if", "inline", "linksection", "noalias", "noinline", "noreturn", "nosuspend",
    "null", "opaque", "or", "orelse", "packed", "pub", "resume", "return", "struct", "suspend",
    "switch", "test", "threadlocal", "true", "try", "type", "undefined", "union", "unreachable",
    "usingnamespace", "var", "volatile", "while",
    // C11 / C23 / C++17 / C++20 / HIP keywords (excluding duplicates already listed above).
    "_Alignas", "_Alignof", "_Atomic", "_BitInt", "_Bool", "_Complex", "_Decimal128",
    "_Decimal32", "_Decimal64", "_Generic", "_Imaginary", "_Noreturn", "_Static_assert",
    "_Thread_local", "alignas", "alignof", "and_eq", "auto", "bitand", "bitor", "case",
    "char", "char8_t", "char16_t", "char32_t", "class", "co_await", "co_return", "co_yield",
    "compl", "concept", "const_cast", "consteval", "constexpr", "constinit", "decltype",
    "default", "delete", "do", "double", "dynamic_cast", "explicit", "float", "friend",
    "goto", "int", "long", "mutable", "namespace", "new", "noexcept", "not", "not_eq",
    "nullptr", "operator", "or_eq", "private", "protected", "public", "register",
    "reinterpret_cast", "requires", "restrict", "short", "signed", "sizeof", "static",
    "static_assert", "static_cast", "template", "this", "thread_local", "throw", "typedef",
    "typeid", "typename", "typeof", "typeof_unqual", "unsigned", "using", "virtual", "void",
    "wchar_t", "xor", "xor_eq",
    // Metal MSL keywords / address-space & entry qualifiers.
    "bfloat", "buffer", "constant", "device", "fragment", "half", "kernel", "mesh", "metal",
    "object", "object_data", "ray_data", "sampler", "texture", "thread", "threadgroup",
    "threadgroup_imageblock", "vertex", "visible",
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
    @setEvalBranchQuota(100_000);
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

comptime {
    comptimeValidatePackage(PILOT_PACKAGE);
}
