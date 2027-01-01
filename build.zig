const std = @import("std");
const kir_targets = @import("tools/kir/targets.zig");

const STD_FORBID_INSNS = [_][]const u8{
    "flat_load_|flat_store_",
    "v_movrel",
};

const KernelAuditSpec = struct {
    name: []const u8,
    max_vgprs: []const u8,
    max_sgprs: ?[]const u8 = null,
    require_insns: []const []const u8 = &.{},
    forbid_insns: []const []const u8 = &.{},
};

fn isSupportedRdnaArch(arch: []const u8) bool {
    const supported = [_][]const u8{
        "gfx1011", "gfx1012",
        "gfx1030", "gfx1031",
        "gfx1032", "gfx1033",
        "gfx1034", "gfx1035",
        "gfx1036", "gfx1100",
        "gfx1101", "gfx1102",
        "gfx1103",
    };
    for (supported) |s| {
        if (std.mem.eql(u8, arch, s)) return true;
    }
    return false;
}

fn pathExists(b: *std.Build, path: []const u8) bool {
    std.Io.Dir.cwd().access(b.graph.io, path, .{}) catch return false;
    return true;
}

fn isRocmVersionPrefix(b: *std.Build, root: []const u8, prefix: []const u8) bool {
    const ver_path = b.fmt("{s}/.info/version", .{root});
    const ver = std.Io.Dir.cwd().readFileAlloc(b.graph.io, ver_path, b.allocator, .limited(64)) catch return false;
    const trimmed = std.mem.trim(u8, ver, " \t\r\n");
    return std.mem.startsWith(u8, trimmed, prefix) and pathExists(b, b.fmt("{s}/llvm/bin/clang", .{root}));
}

fn resolveDefaultRocmPath(b: *std.Build) []const u8 {
    // Prefer CI-matching ROCm 10.2.x, then allowed ROCm 7.14.x, then generic /opt/rocm.
    const ci_roots = [_][]const u8{
        "/opt/rocm/core-10.2",
        "/opt/rocm-10.2.0",
    };
    for (ci_roots) |root| {
        if (pathExists(b, b.fmt("{s}/llvm/bin/clang", .{root}))) return root;
    }
    if (isRocmVersionPrefix(b, "/opt/rocm", "10.2.")) return "/opt/rocm";
    const allowed_roots = [_][]const u8{
        "/opt/rocm/core-7.14",
        "/opt/rocm-7.14.0",
    };
    for (allowed_roots) |root| {
        if (pathExists(b, b.fmt("{s}/llvm/bin/clang", .{root}))) return root;
    }
    if (isRocmVersionPrefix(b, "/opt/rocm", "7.14.")) return "/opt/rocm";
    if (pathExists(b, "/opt/rocm/llvm/bin/clang")) return "/opt/rocm";
    return "/opt/rocm/core-10.2";
}

fn resolveDefaultLlvmBin(b: *std.Build, rocm_path: []const u8) []const u8 {
    const derived = b.fmt("{s}/llvm/bin", .{rocm_path});
    if (pathExists(b, b.fmt("{s}/clang", .{derived}))) return derived;
    const default_root = resolveDefaultRocmPath(b);
    return b.fmt("{s}/llvm/bin", .{default_root});
}

fn detectHostGpuArch(b: *std.Build) ?[]const u8 {
    for (0..32) |node| {
        const gid_path = b.fmt("/sys/class/kfd/kfd/topology/nodes/{d}/gpu_id", .{node});
        const gid_raw = std.Io.Dir.cwd().readFileAlloc(b.graph.io, gid_path, b.allocator, .limited(64)) catch continue;
        const gpu_id = std.fmt.parseInt(u32, std.mem.trim(u8, gid_raw, " \t\r\n"), 10) catch continue;
        if (gpu_id == 0) continue;

        const prop_path = b.fmt("/sys/class/kfd/kfd/topology/nodes/{d}/properties", .{node});
        const props = std.Io.Dir.cwd().readFileAlloc(b.graph.io, prop_path, b.allocator, .limited(8192)) catch continue;
        var lines = std.mem.splitScalar(u8, props, '\n');
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (!std.mem.startsWith(u8, trimmed, "gfx_target_version")) continue;
            const val_str = std.mem.trim(u8, trimmed["gfx_target_version".len..], " \t");
            const v = std.fmt.parseInt(u32, val_str, 10) catch break;
            const arch = b.fmt("gfx{d}{x}{x}", .{ v / 10000, (v / 100) % 100, v % 100 });
            if (isSupportedRdnaArch(arch)) return arch;
        }
    }
    return null;
}

fn buildHostKirTool(b: *std.Build) *std.Build.Step.Compile {
    const kir_exe = b.addExecutable(.{
        .name = "kir",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/kir/main.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseFast,
        }),
    });
    kir_exe.use_llvm = true;
    return kir_exe;
}

const BuiltHsacoEntry = struct {
    arch: []const u8,
    name: []const u8,
    file: std.Build.LazyPath,
};

const KNOWN_HIP_GROUPS = [_][]const u8{
    "common",
    "quant",
    "deepseek41",
    "glimmer",
    "hy41",
    "inkling2",
    "lfm3",
    "mistral5",
    "qwen4",
};

fn hipGroupIndex(name: []const u8) ?usize {
    for (KNOWN_HIP_GROUPS, 0..) |g, i| {
        if (std.mem.eql(u8, name, g)) return i;
    }
    return null;
}

fn isKnownHipGroup(name: []const u8) bool {
    return hipGroupIndex(name) != null;
}

fn kernelGroupFromSrcRel(src_rel: []const u8) ?[]const u8 {
    const prefixes = [_][]const u8{ "kernels/hip/", "kernels/metal/" };
    for (prefixes) |prefix| {
        if (std.mem.startsWith(u8, src_rel, prefix)) {
            const rest = src_rel[prefix.len..];
            const slash = std.mem.indexOfScalar(u8, rest, '/') orelse return null;
            return rest[0..slash];
        }
    }
    return null;
}

fn parseOnlyModels(b: *std.Build, raw: []const u8) []const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |tok| {
        const name = std.mem.trim(u8, tok, " \t");
        if (name.len == 0) {
            std.debug.panic("Empty entry in -Donly-models={s}", .{raw});
        }
        if (!isKnownHipGroup(name)) {
            std.debug.panic("Unknown model dir '{s}' in -Donly-models={s} (expected comma-separated deepseek41, glimmer, hy41, inkling2, lfm3, mistral5, qwen4, common, quant)", .{ name, raw });
        }
        for (list.items) |prev| {
            if (std.mem.eql(u8, prev, name)) {
                std.debug.panic("Duplicate model dir '{s}' in -Donly-models={s}", .{ name, raw });
            }
        }
        list.append(b.allocator, name) catch @panic("OOM");
    }
    if (list.items.len == 0) {
        std.debug.panic("Empty -Donly-models={s}", .{raw});
    }
    return list.toOwnedSlice(b.allocator) catch @panic("OOM");
}

fn modelEnabled(only_models: ?[]const []const u8, name: []const u8) bool {
    const models = only_models orelse return true;
    for (models) |m| {
        if (std.mem.eql(u8, m, name)) return true;
    }
    return false;
}

const HipBuildFilter = struct {
    module_stem: ?[]const u8 = null,
    only_models: ?[]const []const u8 = null,
    hsaco_step: ?*std.Build.Step = null,
    matched_module: bool = false,
    matched_groups: [KNOWN_HIP_GROUPS.len]bool = @splat(false),
    matched_count: usize = 0,

    fn matches(self: *HipBuildFilter, src_rel: []const u8, stem: []const u8) bool {
        const grp_opt = kernelGroupFromSrcRel(src_rel);
        if (self.only_models) |models| {
            const grp = grp_opt orelse return false;
            var group_ok = std.mem.eql(u8, grp, "common") or std.mem.eql(u8, grp, "quant");
            if (!group_ok) {
                for (models) |m| {
                    if (std.mem.eql(u8, grp, m)) {
                        group_ok = true;
                        break;
                    }
                }
            }
            if (!group_ok) return false;
        }
        if (self.module_stem) |want| {
            if (!std.mem.eql(u8, stem, want)) return false;
            self.matched_module = true;
        }
        if (grp_opt) |grp| {
            if (hipGroupIndex(grp)) |gi| self.matched_groups[gi] = true;
        }
        self.matched_count += 1;
        return true;
    }
};

fn buildHipHsacoModule(
    b: *std.Build,
    kir_exe: *std.Build.Step.Compile,
    llvm_bin: []const u8,
    rocm_path: []const u8,
    gpu_arch: []const u8,
    multi_arch: bool,
    filter: *HipBuildFilter,
    built_hsacos: ?*std.ArrayList(BuiltHsacoEntry),
    src_rel: []const u8,
    stem: []const u8,
    isa_audit_step: *std.Build.Step,
    audits: []const KernelAuditSpec,
) ?std.Build.LazyPath {
    if (!filter.matches(src_rel, stem)) return null;

    const clang = b.fmt("{s}/clang", .{llvm_bin});
    const llvm_mc = b.fmt("{s}/llvm-mc", .{llvm_bin});
    const ld_lld = b.fmt("{s}/ld.lld", .{llvm_bin});

    const s_cmd = b.addSystemCommand(&.{
        clang,
        "-x",
        "hip",
        "--cuda-device-only",
        b.fmt("--rocm-path={s}", .{rocm_path}),
        "-O3",
        b.fmt("--offload-arch={s}", .{gpu_arch}),
        "-S",
    });
    // Work around ROCm 10.2.0 / clang 24.0.0git pre-RA MachineScheduler miscompile on gfx1100
    // (qwen4_hi2v7_slice emits sq_intr type 2 / token corruption under default -O3 and -O2;
    // -fno-strict-aliasing and -enable-post-misched=0 still fail, -enable-misched=0 passes 82/82 + 2x71K needle).
    if (std.mem.eql(u8, gpu_arch, "gfx1100") and std.mem.eql(u8, stem, "qwen4_hi2v7_slice")) {
        s_cmd.addArg("-mllvm");
        s_cmd.addArg("-enable-misched=0");
    }
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("abi"));
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("kernels/hip/common"));
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("kernels/hip/quant"));
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("kernels/hip/qwen4"));
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("kernels/hip/inkling2"));
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("kernels/hip/lfm3"));
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("kernels/hip/mistral5"));
    s_cmd.addArg("-I");
    s_cmd.addDirectoryArg(b.path("kernels/hip/hy41"));
    s_cmd.addArg("-Xclang");
    s_cmd.addArg("-dependency-file");
    s_cmd.addArg("-Xclang");
    _ = s_cmd.addDepFileOutputArg2(b.fmt("{s}_{s}.d", .{ gpu_arch, stem }), .{});
    s_cmd.addArg("-Xclang");
    s_cmd.addArg("-MT");
    s_cmd.addArg("-Xclang");
    s_cmd.addArg(b.fmt("{s}_{s}.s", .{ gpu_arch, stem }));
    s_cmd.addFileArg(b.path(src_rel));
    s_cmd.addArg("-o");
    const s_file = s_cmd.addOutputFileArg(b.fmt("{s}_{s}.s", .{ gpu_arch, stem }));

    const mc_cmd = b.addSystemCommand(&.{
        llvm_mc,
        "-triple",
        "amdgcn-amd-amdhsa",
        b.fmt("-mcpu={s}", .{gpu_arch}),
        "-filetype=obj",
    });
    mc_cmd.addFileArg(s_file);
    mc_cmd.addArg("-o");
    const obj_file = mc_cmd.addOutputFileArg(b.fmt("{s}_{s}.o", .{ gpu_arch, stem }));

    const ld_cmd = b.addSystemCommand(&.{ ld_lld, "-shared" });
    ld_cmd.addFileArg(obj_file);
    ld_cmd.addArg("-o");
    const hsaco_file = ld_cmd.addOutputFileArg(b.fmt("{s}_{s}.hsaco", .{ gpu_arch, stem }));

    const install_rel = if (multi_arch)
        b.fmt("{s}/{s}.hsaco", .{ gpu_arch, stem })
    else
        b.fmt("{s}.hsaco", .{stem});
    const install_step = b.addInstallFileWithDir(hsaco_file, .{ .custom = "hsaco" }, install_rel);
    const disasm_file_opt: ?std.Build.LazyPath = if (audits.len > 0) blk: {
        const llvm_objdump = b.fmt("{s}/llvm-objdump", .{llvm_bin});
        const objdump_cmd = b.addSystemCommand(&.{
            llvm_objdump,
            b.fmt("--mcpu={s}", .{gpu_arch}),
            "-d",
        });
        objdump_cmd.addFileArg(hsaco_file);
        break :blk objdump_cmd.captureStdOut(.{
            .basename = b.fmt("{s}_{s}.disasm", .{ gpu_arch, stem }),
        });
    } else null;
    for (audits) |aud| {
        const audit_cmd = b.addRunArtifact(kir_exe);
        audit_cmd.addArgs(&.{
            "check-isa",
            "--mcpu",
            gpu_arch,
            "--kernel",
            aud.name,
            "--max-vgprs",
            aud.max_vgprs,
        });
        audit_cmd.addArg("--disasm");
        audit_cmd.addFileArg(disasm_file_opt.?);
        if (aud.max_sgprs) |ms| {
            audit_cmd.addArgs(&.{ "--max-sgprs", ms });
        }
        for (aud.require_insns) |pat| {
            audit_cmd.addArgs(&.{ "--require-insn", pat });
        }
        for (STD_FORBID_INSNS) |pat| {
            audit_cmd.addArgs(&.{ "--forbid-insn", pat });
        }
        for (aud.forbid_insns) |pat| {
            if (std.mem.eql(u8, pat, "flat_load_|flat_store_") or
                std.mem.eql(u8, pat, "flat_load_") or
                std.mem.eql(u8, pat, "v_movrel")) continue;
            audit_cmd.addArgs(&.{ "--forbid-insn", pat });
        }
        audit_cmd.addArg("--hsaco");
        audit_cmd.addFileArg(hsaco_file);
        isa_audit_step.dependOn(&audit_cmd.step);
        install_step.step.dependOn(&audit_cmd.step);
    }
    if (filter.hsaco_step) |hs| hs.dependOn(&install_step.step);
    b.getInstallStep().dependOn(&install_step.step);
    if (built_hsacos) |list| {
        list.append(b.allocator, .{
            .arch = gpu_arch,
            .name = b.fmt("{s}.hsaco", .{stem}),
            .file = hsaco_file,
        }) catch @panic("OOM");
    }
    return hsaco_file;
}

fn resolveTargetArches(b: *std.Build, raw_arch: []const u8) []const []const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    if (std.mem.eql(u8, raw_arch, "auto")) {
        list.append(b.allocator, detectHostGpuArch(b) orelse "gfx1030") catch @panic("OOM");
        return list.toOwnedSlice(b.allocator) catch @panic("OOM");
    }
    const expanded = if (std.mem.eql(u8, raw_arch, "both")) "gfx1030,gfx1100" else raw_arch;
    var it = std.mem.splitScalar(u8, expanded, ',');
    while (it.next()) |tok| {
        const arch = std.mem.trim(u8, tok, " \t");
        if (arch.len == 0) {
            std.debug.panic("Empty arch in -Dgpu-arch={s}", .{raw_arch});
        }
        if (!isSupportedRdnaArch(arch)) {
            std.debug.panic("Unsupported -Dgpu-arch={s} (expected auto, both, or comma-separated gfx1011..gfx1012, gfx1030..gfx1036, gfx1100..gfx1103)", .{arch});
        }
        for (list.items) |prev| {
            if (std.mem.eql(u8, prev, arch)) {
                std.debug.panic("Duplicate arch '{s}' in -Dgpu-arch={s}", .{ arch, raw_arch });
            }
        }
        list.append(b.allocator, arch) catch @panic("OOM");
    }
    if (list.items.len == 0) {
        std.debug.panic("Empty -Dgpu-arch={s}", .{raw_arch});
    }
    return list.toOwnedSlice(b.allocator) catch @panic("OOM");
}

fn buildAllHipModulesForArch(
    b: *std.Build,
    kir_exe: *std.Build.Step.Compile,
    llvm_bin: []const u8,
    rocm_path: []const u8,
    gpu_arch: []const u8,
    multi_arch: bool,
    filter: *HipBuildFilter,
    built_hsacos: ?*std.ArrayList(BuiltHsacoEntry),
    isa_audit_step: *std.Build.Step,
) ?std.Build.LazyPath {
    const is_rdna1 = std.mem.startsWith(u8, gpu_arch, "gfx101");
    const is_rdna3 = std.mem.startsWith(u8, gpu_arch, "gfx11");
    const DOT2_F16 = "v_dot2c_f32_f16|v_dot2_f32_f16|v_dot2acc_f32_f16";
    const DOT4_I8 = "v_dot4c_i32_i8|v_dot4_i32_i8|v_dot4_i32_iu8";
    const DOT8_I4 = "v_dot8_i32_i4";
    const WMMA_F16 = "v_wmma_f32_16x16x16_f16";
    const WMMA_IU8 = "v_wmma_i32_16x16x16_iu8";

    // -----------------------------------------------------------------------
    // 1. Offline shared HIP doorbell probe -> .hsaco (doorbell_ping.hip)
    // -----------------------------------------------------------------------
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/doorbell_ping.hip", "doorbell_ping", isa_audit_step, &.{
        .{
            .name = "hix2_doorbell_ping",
            .max_vgprs = "8",
            .require_insns = &.{ "global_store_dwordx2|global_store_b64", "glc slc" },
        },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/kir_hw_probes.hip", "kir_hw_probes", isa_audit_step, &.{
        .{
            .name = "hix2_probe_bvh4",
            .max_vgprs = "64",
            .require_insns = if (std.mem.startsWith(u8, gpu_arch, "gfx101")) &.{} else &.{"image_bvh"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_probe_gds_gws",
            .max_vgprs = "48",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_probe_tmu_dcc",
            .max_vgprs = "48",
            .require_insns = &.{"slc"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_probe_pcie_bar_atomic",
            .max_vgprs = "48",
            .require_insns = &.{ "global_atomic_", if (is_rdna3) "global_store_b32" else "global_store_dword" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_probe_mall_policy",
            .max_vgprs = "48",
            .require_insns = &.{
                "global_load_.*slc",
                "global_store_.*slc",
                if (is_rdna3) "global_load_b32.*glc" else "global_load_dword.*glc",
            },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/kir_portable_probe.hip", "kir_portable_probe", isa_audit_step, &.{
        .{
            .name = "hix2_kir_portable_i8_sdot4",
            .max_vgprs = "128",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_kir_portable_i8_auto",
            .max_vgprs = "128",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });

    // -----------------------------------------------------------------------
    // 2. Offline minimal HIP-C++ -> .s -> .o -> .hsaco (Phase 0 + 1A + 1B)
    // -----------------------------------------------------------------------
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/fwht128_dpp.hip", "fwht128_dpp", isa_audit_step, &.{
        .{
            .name = "hix2_fwht128_f16",
            .max_vgprs = "48",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"ds_write|ds_read"},
        },
        .{
            .name = "hix2_fwht128_scale_f16",
            .max_vgprs = "48",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"ds_write|ds_read"},
        },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/common_ops.hip", "common_ops", isa_audit_step, &.{
        .{ .name = "hix2_rms_norm_f32_to_f16", .max_vgprs = "48" },
        .{ .name = "hix2_dense_gemv_f16", .max_vgprs = "48", .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_dense_gemv_pair_f16", .max_vgprs = "48", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dense_gemv_f16_m8", .max_vgprs = "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dense_gemv_f16_smalln", .max_vgprs = "64", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_gemv_f16_multi", .max_vgprs = "48", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_|ds_write|ds_read"} },
        .{ .name = "hix2_batched_dense_multi", .max_vgprs = "96", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_moe_weighted_accum_f32", .max_vgprs = "32" },
        .{ .name = "hix2_moe_weighted_sum_f32", .max_vgprs = "32" },
        .{ .name = "hix2_copy_f32", .max_vgprs = "16" },
        .{ .name = "hix2_copy_bytes_u32", .max_vgprs = "24" },
        .{ .name = "hix2_batch_copy_u32", .max_vgprs = "24" },
        .{ .name = "hix2_softcap_argmax_f32", .max_vgprs = "32" },
        .{ .name = "hix2_softcap_argmax_val_f32", .max_vgprs = "32" },
        .{ .name = "hix2_batched_softcap_argmax", .max_vgprs = "32" },
        .{ .name = "hix2_softcap_argmax_part_f32", .max_vgprs = "32" },
        .{ .name = "hix2_softcap_argmax_final_f32", .max_vgprs = "32" },
        .{ .name = "hix2_sample_logits_f32", .max_vgprs = "64" },
        .{ .name = "hix2_softcap_argmax_f32_chain", .max_vgprs = "48", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_batched_softcap_argmax_chain", .max_vgprs = "48", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_softcap_argmax_part_f32_chain", .max_vgprs = "48", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_softcap_argmax_final_f32_chain", .max_vgprs = "48", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_sample_logits_f32_chain", .max_vgprs = "72", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/solospec_emit.hip", "solospec_kir", isa_audit_step, &.{
        .{ .name = "hix2_solospec_soft_embed_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_solospec_lora_down_f16", .max_vgprs = "48", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_solospec_lora_up_add_f16", .max_vgprs = "48", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_solospec_carry_part_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_solospec_carry_final_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_solospec_carry_tp_merge_f32", .max_vgprs = "48", .require_insns = &.{ if (is_rdna3) "buffer_gl0_inv" else "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_solospec_router_shared_topk_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_solospec_litetree_cand_part_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_solospec_litetree_cand_final_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_solospec_litetree_proj_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_solospec_litetree_score_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/kir_spec_ops.hip", "kir_spec_ops", isa_audit_step, &.{
        .{
            .name = "hix2_kir_spec_verify_greedy",
            .max_vgprs = "64",
            .max_sgprs = "96",
            .require_insns = &.{"v_permlanex16_b32"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_kir_spec_verify_stochastic",
            .max_vgprs = "96",
            .max_sgprs = "96",
            .require_insns = &.{"v_permlanex16_b32"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_kir_spec_rollback_copy",
            .max_vgprs = "48",
            .max_sgprs = "96",
            .require_insns = &.{"global_load_.*slc"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_kir_mpk_step_epilogue",
            .max_vgprs = "32",
            .max_sgprs = "64",
            .require_insns = &.{"global_atomic_"},
            .forbid_insns = &.{ "flat_load_|flat_store_", "flat_atomic_" },
        },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/moe_adaptive_kir.hip", "moe_adaptive_kir", isa_audit_step, &.{
        .{ .name = "hix2_moe_adaptive_skip_f32", .max_vgprs = "48", .require_insns = &.{"v_permlanex16_b32"}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/spotlight_gqa_kir.hip", "spotlight_gqa_kir", isa_audit_step, &.{
        .{ .name = "hix2_spotlight_gqa_lse_f16", .max_vgprs = "80", .max_sgprs = "96", .require_insns = &.{ DOT2_F16, "v_permlanex16_b32" }, .forbid_insns = &.{ "flat_load_|flat_store_", "flat_atomic_" } },
        .{ .name = "hix2_spotlight_gqa_accum_f16", .max_vgprs = "80", .max_sgprs = "96", .require_insns = &.{ DOT2_F16, "v_permlanex16_b32" }, .forbid_insns = &.{ "flat_load_|flat_store_", "flat_atomic_" } },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/hi2_gemv.hip", "hi2_gemv", isa_audit_step, &.{
        .{
            .name = "hix2_hi2_gemv_f16",
            .max_vgprs = if (is_rdna3) "96" else "64",
            .require_insns = &.{ "v_perm_b32", DOT2_F16, "global_load_.*slc" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/hi2_v5.hip", "hi2_v5", isa_audit_step, &.{
        .{
            .name = "hix2_v5_fwht_quant_i8",
            .max_vgprs = "64",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
        },
        .{
            .name = "hix2_v5_fwht_quant_i8_multirow",
            .max_vgprs = "48",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
        },
        .{
            .name = "hix2_v5_unrot_out_128",
            .max_vgprs = "48",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"ds_write|ds_read"},
        },
        .{
            .name = "hix2_v5_gemv_a8",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
            .forbid_insns = &.{"ds_write|ds_read"},
        },
        .{
            .name = "hix2_v5_gemv_a8_splitk",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
            .forbid_insns = &.{"ds_write|ds_read"},
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk2",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk4",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk4_conv_silu",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemv_a8_grouped",
            .max_vgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
            .forbid_insns = &.{"ds_write|ds_read"},
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk2_grouped",
            .max_vgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk4_grouped",
            .max_vgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk4_m8",
            .max_vgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemv_a8_cta_sk4_conv_silu_m8",
            .max_vgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" },
        },
        .{
            .name = "hix2_v5_gemm_a8",
            .max_vgprs = "192",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_"},
        },
        .{
            .name = "hix2_v5_gemm_a8_splitk",
            .max_vgprs = "192",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_"},
        },
        .{
            .name = "hix2_v5_gemm_a8_bm16",
            .max_vgprs = "128",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_"},
        },
        .{
            .name = "hix2_v5_gemm_a8_bm16_splitk",
            .max_vgprs = "128",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_"},
        },
        .{
            .name = "hix2_v5_gemm_a8_bm64",
            .max_vgprs = "208",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_"},
        },
        .{
            .name = "hix2_v5_gemm_a8_bm64_splitk",
            .max_vgprs = "208",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_"},
        },
        .{
            .name = "hix2_v5_gemm_a8_bm64_bn128",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v5_gemm_a8_bm64_bn128_splitk",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v5_splitk_reduce",
            .max_vgprs = "48",
            .forbid_insns = &.{"flat_load_"},
        },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/hi2_v6.hip", "hi2_v6", isa_audit_step, &.{
        .{
            .name = "hix2_v6_gemv_a8",
            .max_vgprs = if (is_rdna3) "128" else "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cta_sk4",
            .max_vgprs = if (is_rdna3) "128" else "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_smallk",
            .max_vgprs = if (is_rdna3) "128" else "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_m4",
            .max_vgprs = if (is_rdna3) "128" else "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_m6",
            .max_vgprs = if (is_rdna3) "128" else "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_m8",
            .max_vgprs = if (is_rdna3) "128" else "112",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_grouped",
            .max_vgprs = if (is_rdna3) "128" else if (is_rdna1) "104" else "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cid18_soa_m4",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cid18_soa_m8",
            .max_vgprs = if (is_rdna3) "128" else "112",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cid18_soa_grouped",
            .max_vgprs = if (is_rdna3) "112" else "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cid2_soa_m4",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cid2_soa_m8",
            .max_vgprs = if (is_rdna3) "128" else "112",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cid2_soa_grouped",
            .max_vgprs = if (is_rdna3) "112" else "96",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cid5_soa_m4",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cid5_soa_m8",
            .max_vgprs = if (is_rdna3) "128" else "112",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cid5_soa_grouped",
            .max_vgprs = if (is_rdna3) "112" else "96",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cid6_soa_m4",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cid6_soa_m8",
            .max_vgprs = if (is_rdna3) "128" else "112",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_cid6_soa_grouped",
            .max_vgprs = if (is_rdna3) "112" else "96",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_soa_fast_grouped",
            .max_vgprs = if (is_rdna3) "112" else "80",
            .max_sgprs = "96",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_wo_a_soa_m6",
            .max_vgprs = if (is_rdna3) "128" else "96",
            .max_sgprs = "96",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_plain8_soa_m4",
            .max_vgprs = if (is_rdna3) "80" else "64",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemv_a8_plain8_soa_m8",
            .max_vgprs = if (is_rdna3) "112" else "96",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8",
            .max_vgprs = "160",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm16",
            .max_vgprs = "128",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm64",
            .max_vgprs = "208",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm64_bn128",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm64_bn128_plain8",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm64_bn128_cid9",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm64_bn128_cid18",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm64_bn128_cid2",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm64_bn128_cid5",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm64_bn128_soa",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm32_bn128",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm32_bn128_plain8",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm32_bn128_cid9",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm32_bn128_soa",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_splitk",
            .max_vgprs = "160",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm16_splitk",
            .max_vgprs = "128",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_gemm_a8_bm64_splitk",
            .max_vgprs = "208",
            .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_splitk_reduce",
            .max_vgprs = "48",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_decode_to_i8_nosoa",
            .max_vgprs = "128",
            .require_insns = &.{"v_perm_b32"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_decode_to_i8_soa",
            .max_vgprs = "128",
            .require_insns = &.{"v_perm_b32"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_decode_to_i8_soa_coop",
            .max_vgprs = "128",
            .require_insns = &.{"v_perm_b32"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_64x128x64",
            .max_vgprs = "96",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_64x128x64_splitk",
            .max_vgprs = "96",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_64x128x64_blk",
            .max_vgprs = "128",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_64x128x64_blk_splitk",
            .max_vgprs = "128",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_32x128x64",
            .max_vgprs = "96",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_32x128x64_splitk",
            .max_vgprs = "96",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_32x128x64_blk",
            .max_vgprs = "128",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_32x128x64_blk_splitk",
            .max_vgprs = "128",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_64x128x64_plain8",
            .max_vgprs = "96",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_|v_readlane_b32"},
        },
        .{
            .name = "hix2_v6_pf_dot4_32x128x64_cid2",
            .max_vgprs = "96",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_32x128x64_cid5",
            .max_vgprs = "96",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_32x128x64_cid6",
            .max_vgprs = "96",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_32x128x64_cid17",
            .max_vgprs = "96",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_32x128x64_soa_fast",
            .max_vgprs = "96",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_32x128x64_soa",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_32x128x64_soa_fast_dual",
            .max_vgprs = "96",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_pf_dot4_64x128x64_soa_fast",
            .max_vgprs = "128",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_mul_row_scale",
            .max_vgprs = "32",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_mul_row_scale_moe",
            .max_vgprs = "32",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_unrot_out_128",
            .max_vgprs = "48",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v6_unrot_out_128_moe",
            .max_vgprs = "48",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/hi2_v7.hip", "hi2_v7", isa_audit_step, &.{
        .{
            .name = "hix2_v7_decode_to_i8",
            .max_vgprs = if (is_rdna3) "72" else "64",
            .max_sgprs = "96",
            .require_insns = &.{"v_perm_b32"},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_hi2_v7_decode_to_i4_g32",
            .max_vgprs = if (is_rdna3) "72" else "64",
            .max_sgprs = "96",
            .require_insns = &.{"v_perm_b32"},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_strip_outliers",
            .max_vgprs = "32",
            .max_sgprs = "64",
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_w4nl_perm",
            .max_vgprs = if (is_rdna3) "72" else "64",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_mxfp_e2m1_k2",
            .max_vgprs = if (is_rdna3) "72" else "64",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_mxfp_e2m1_k3",
            .max_vgprs = if (is_rdna3) "72" else "64",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_draft_u2",
            .max_vgprs = if (is_rdna3) "72" else "64",
            .max_sgprs = "96",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_w4nl_perm",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_mxfp_e2m1_k2",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_mxfp_e2m1_k3",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_v6_tri",
            .max_vgprs = if (is_rdna3) "72" else "64",
            .max_sgprs = "96",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_v6_p3sum",
            .max_vgprs = if (is_rdna3) "72" else "64",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_plain8",
            .max_vgprs = if (is_rdna3) "72" else "64",
            .max_sgprs = "96",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_v6_tri",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .max_sgprs = "96",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_v6_p3sum",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_plain8",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .max_sgprs = "96",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_apply_epilogue",
            .max_vgprs = "48",
            .max_sgprs = "64",
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_fwht_i8",
            .max_vgprs = if (is_rdna3) "72" else "64",
            .max_sgprs = "96",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemv_pair",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemv_pair_unrot128",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemv_pair_sk4",
            .max_vgprs = "72",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_plain8_u4_m1",
            .max_vgprs = "32",
            .max_sgprs = "64",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_plain8_sk4_m1",
            .max_vgprs = "32",
            .max_sgprs = "64",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_plain8_sk8_m1",
            .max_vgprs = "32",
            .max_sgprs = "64",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_plain8_sk4_m4",
            .max_vgprs = "40",
            .max_sgprs = "64",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_plain8_sk4_m8",
            .max_vgprs = "64",
            .max_sgprs = "80",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_plain8_sdot4_bm64_bn64",
            .max_vgprs = "72",
            .max_sgprs = "96",
            .require_insns = &.{ "ds_read2_b64|ds_load_2addr_b64|ds_read_b64|ds_load_b64", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_plain8_sdot4_bm64_bn128",
            .max_vgprs = if (is_rdna3) "176" else "120",
            .max_sgprs = "104",
            .require_insns = &.{ "ds_read_b128|ds_load_b128", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_p3tri_sdot4_bm64_bn64",
            .max_vgprs = if (std.mem.startsWith(u8, gpu_arch, "gfx101")) "128" else "72",
            .max_sgprs = "64",
            .require_insns = &.{ "v_perm_b32", "ds_read_b128|ds_load_b128", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_p3tri_exp64_sdot4_bm64_bn64",
            .max_vgprs = "104",
            .max_sgprs = "80",
            .require_insns = &.{ "v_perm_b32", "ds_read_b128|ds_load_b128", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_p3tri_c5_sdot4_bm128_bn64",
            .max_vgprs = "96",
            .max_sgprs = "64",
            .require_insns = &.{ "ds_read_b128|ds_load_b128", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_p3tri_c6_sdot4_bm128_bn64",
            .max_vgprs = "96",
            .max_sgprs = "64",
            .require_insns = &.{ "ds_read_b128|ds_load_b128", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_p3tri_exp64_c6_sdot4_bm128_bn64",
            .max_vgprs = "128",
            .max_sgprs = "80",
            .require_insns = &.{ "ds_read_b128|ds_load_b128", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_sk4_m1",
            .max_vgprs = "64",
            .max_sgprs = "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_sk8_m1",
            .max_vgprs = "64",
            .max_sgprs = "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_sk4_m4",
            .max_vgprs = "72",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_sk4_m8",
            .max_vgprs = if (std.mem.startsWith(u8, gpu_arch, "gfx101")) "104" else "80",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_exp64_sk4_m1",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .max_sgprs = "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_exp64_sk8_m1",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .max_sgprs = "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_exp64_sk4_m4",
            .max_vgprs = if (std.mem.startsWith(u8, gpu_arch, "gfx101")) "160" else "128",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_exp64_sk4_m8",
            .max_vgprs = if (std.mem.startsWith(u8, gpu_arch, "gfx101")) "256" else "168",
            .max_sgprs = "96",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_c5_sk8_m1",
            .max_vgprs = "64",
            .max_sgprs = "64",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_c6_sk4_m1",
            .max_vgprs = "64",
            .max_sgprs = "64",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_c17_sk4_m1",
            .max_vgprs = "64",
            .max_sgprs = "64",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_c18_sk4_m1",
            .max_vgprs = "64",
            .max_sgprs = "64",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_exp64_c6_sk4_m1",
            .max_vgprs = if (is_rdna3) "72" else "64",
            .max_sgprs = "64",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_exp64_c17_sk4_m1",
            .max_vgprs = "64",
            .max_sgprs = "64",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_exp64_c6_sk4_m4",
            .max_vgprs = if (std.mem.startsWith(u8, gpu_arch, "gfx101")) "120" else if (is_rdna3) "96" else "80",
            .max_sgprs = "64",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_exp64_c17_sk4_m4",
            .max_vgprs = if (std.mem.startsWith(u8, gpu_arch, "gfx101")) "144" else "112",
            .max_sgprs = "64",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_c5_sk8_m1_rpt2",
            .max_vgprs = if (is_rdna3) "84" else "72",
            .max_sgprs = "48",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_c6_sk8_m1_rpt2",
            .max_vgprs = if (is_rdna3) "96" else "72",
            .max_sgprs = "48",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_c17_sk8_m1_rpt2",
            .max_vgprs = "76",
            .max_sgprs = "48",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_c18_sk8_m1_rpt2",
            .max_vgprs = if (is_rdna3) "88" else "72",
            .max_sgprs = "48",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_exp64_c6_sk8_m1_rpt2",
            .max_vgprs = "64",
            .max_sgprs = "48",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_exp64_c17_sk8_m1_rpt2",
            .max_vgprs = "84",
            .max_sgprs = "48",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_c5_sk16_m1_rpt2",
            .max_vgprs = if (is_rdna3) "88" else "76",
            .max_sgprs = "48",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_c6_sk16_m1_rpt2",
            .max_vgprs = if (is_rdna3) "96" else "72",
            .max_sgprs = "48",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_c17_sk16_m1_rpt2",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .max_sgprs = "48",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_c18_sk16_m1_rpt2",
            .max_vgprs = if (is_rdna3) "88" else "72",
            .max_sgprs = "48",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_exp64_c6_sk16_m1_rpt2",
            .max_vgprs = "64",
            .max_sgprs = "48",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_p3tri_exp64_c17_sk16_m1_rpt2",
            .max_vgprs = "84",
            .max_sgprs = "48",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_plain8_dual_sk8_m1",
            .max_vgprs = "64",
            .max_sgprs = "48",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm32",
            .max_vgprs = "112",
            .max_sgprs = "104",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm32_unrot128",
            .max_vgprs = "112",
            .max_sgprs = "104",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm32_p3tri",
            .max_vgprs = if (is_rdna3) "80" else "64",
            .max_sgprs = "80",
            .require_insns = &.{ "v_perm_b32", "ds_read_b128|ds_load_b128", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm32_unrot128_p3tri",
            .max_vgprs = if (is_rdna3) "80" else "72",
            .max_sgprs = "80",
            .require_insns = &.{ "v_perm_b32", "ds_read_b128|ds_load_b128", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm64_p3tri",
            .max_vgprs = "128",
            .max_sgprs = "104",
            .require_insns = &.{ "v_perm_b32", "ds_read_b128|ds_load_b128", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemm_sorted_sdot4_bm64_unrot128_p3tri",
            .max_vgprs = "128",
            .max_sgprs = "104",
            .require_insns = &.{ "v_perm_b32", "ds_read_b128|ds_load_b128", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemv_pair_sk4_p3tri",
            .max_vgprs = if (is_rdna3) "72" else "64",
            .max_sgprs = "80",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemv_pair_unrot128_p3tri",
            .max_vgprs = if (is_rdna3) "80" else "64",
            .max_sgprs = "64",
            .require_insns = &.{ "v_perm_b32", DOT4_I8 },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_plain8_wmma_m16_sk4",
            .max_vgprs = "64",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemv_plain8_wmma_m16_sk8",
            .max_vgprs = "64",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_plain8_wmma",
            .max_vgprs = if (is_rdna3) "160" else "80",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{DOT4_I8},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_plain8_wmma_128x128",
            .max_vgprs = if (is_rdna3) "128" else "64",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_v6_tri_wmma",
            .max_vgprs = if (is_rdna3) "160" else "80",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{DOT4_I8},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_v6_p3sum_wmma",
            .max_vgprs = if (is_rdna3) "160" else "80",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{DOT4_I8},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_w4nl_perm_wmma",
            .max_vgprs = if (is_rdna3) "160" else "80",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{DOT4_I8},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_mxfp_e2m1_k2_wmma",
            .max_vgprs = if (is_rdna3) "160" else "80",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{DOT4_I8},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_v7_gemm_mxfp_e2m1_k3_wmma",
            .max_vgprs = if (is_rdna3) "160" else "80",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{DOT4_I8},
            .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm32",
            .max_vgprs = if (is_rdna3) "192" else "64",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm64",
            .max_vgprs = if (is_rdna3) "192" else "64",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm32_unrot128",
            .max_vgprs = if (is_rdna3) "192" else "64",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm64_unrot128",
            .max_vgprs = if (is_rdna3) "192" else "64",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm128",
            .max_vgprs = if (is_rdna3) "128" else "64",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_hi2v7_moe_gemm_sorted_wmma_bm128_unrot128",
            .max_vgprs = if (is_rdna3) "128" else "64",
            .max_sgprs = "96",
            .require_insns = if (is_rdna3) &.{"v_wmma_i32_16x16x16_iu8"} else &.{},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/vocab_head.hip", "vocab_head", isa_audit_step, &.{
        .{
            .name = "hix2_kir_vocab_lm_head_quant_a16",
            .max_vgprs = "48",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_kir_vocab_lm_head_nt1_stage",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_kir_vocab_lm_head_nt2_stage",
            .max_vgprs = if (is_rdna3) "96" else "80",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_kir_vocab_lm_head_nt3_scatter",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_kir_vocab_lm_head_nt4_scatter",
            .max_vgprs = if (is_rdna3) "160" else "128",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_kir_vocab_lm_head_gather",
            .max_vgprs = "32",
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });

    // Qwen4-35B-A3B Kernel Modules
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_hc.hip", "qwen4_hc", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_hc_expand_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_norm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_expand_f16_chain", .max_vgprs = "40", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_norm_f16_chain", .max_vgprs = "64", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_silu_div_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_gate_mix_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_combine_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_combine_norm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_combine_norm_quant_inj_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_silu_inj_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_f16", .max_vgprs = "80", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_inj_f16", .max_vgprs = "48", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_32x64_f16", .max_vgprs = if (is_rdna3) "136" else "112", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_64x64_f16", .max_vgprs = if (is_rdna3) "240" else "200", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_quant_rows_i8", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_64x64_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_64x128_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{if (is_rdna3) WMMA_IU8 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_64x128_i8_shat8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{if (is_rdna3) WMMA_IU8 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_silu_inj_64x64_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_silu_inj_64x32_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_silu_inj_64x64_4w_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_silu_inj_32x64_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_silu_inj_64x128_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_splitk_64x64_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_splitk_64x128_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{if (is_rdna3) WMMA_IU8 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_splitk_64x80_i8", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_splitk_reduce_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_inj_i8", .max_vgprs = "48", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_down_silu_inj_gemv_i8", .max_vgprs = "64", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_gemv_i8_m1", .max_vgprs = "40", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_gemv_i8_m4", .max_vgprs = "56", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_hc_up_gate_mix_gemv_i8", .max_vgprs = "80", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/glp_common.hip", "glp_common", isa_audit_step, &.{
        .{ .name = "hix2_kir_glp_add_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_kir_glp_add_f32", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_kir_glp_add_bf16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_kir_glp_project_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_kir_glp_project_f32", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_kir_glp_project_bf16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_kir_glp_basis_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_kir_glp_basis_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_kir_glp_basis_bf16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_kir_act_prog_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_kir_act_prog_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_kir_act_prog_bf16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    const lfm3_block_base_specs = [_]KernelAuditSpec{
        .{ .name = "hix2_lfm3_embed_gather_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_rmsnorm_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_post_add_rmsnorm_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_add_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_layernorm_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_bias_act_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_swiglu_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_short_conv_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_qk_prep_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_split_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_lfm3_attn_combine_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_tiled_f16", .max_vgprs = "208", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_lfm3_attn_tiled_split_f16", .max_vgprs = "208", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_lfm3_attn_d1_f16", .max_vgprs = "208", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_lfm3_attn_d1_split_f16", .max_vgprs = "208", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_lfm3_mlp_swiglu_gemm_64x64", .max_vgprs = "256", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_lfm3_decode_mega_b1_f16", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_lfm3_decode_mega_b1_hi4v2", .max_vgprs = if (is_rdna3) "144" else "128", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (std.mem.startsWith(u8, gpu_arch, "gfx103")) DOT8_I4 else DOT4_I8} },
        .{ .name = "hix2_lfm3_quant_rows_i8", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_decode_mega_b4_f16", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_lfm3_decode_mega_batch_f16", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_lfm3_spotlight_lse_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_lfm3_spotlight_accum_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
    };
    const lfm3_block_specs: []const KernelAuditSpec = if (is_rdna3)
        &lfm3_block_base_specs
    else
        &(lfm3_block_base_specs ++ [_]KernelAuditSpec{
            .{ .name = "hix2_lfm3_attn_tiled_fast_f16", .max_vgprs = "208", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/lfm3/lfm3_block.hip", "lfm3_block", isa_audit_step, lfm3_block_specs);

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/lfm3/lfm3_rkv_attn.hip", "lfm3_rkv_attn", isa_audit_step, &.{
        .{ .name = "hix2_lfm3_qk_prep_rkv", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_split_rkv_8b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_split_rkv_6b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_split_rkv_5b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_split_rkv_4b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_split_rkv_hi4", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{if (std.mem.startsWith(u8, gpu_arch, "gfx103")) DOT8_I4 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_prefill_rkv_8b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_prefill_split_rkv_8b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_prefill_rkv_6b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_prefill_split_rkv_6b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_prefill_rkv_5b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_prefill_split_rkv_5b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_prefill_rkv_4b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_prefill_split_rkv_4b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_prefill_rkv_hi4", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_attn_prefill_split_rkv_hi4", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/glimmer/glimmer_ops.hip", "glimmer_ops", isa_audit_step, &.{
        .{ .name = "hix2_glimmer_rmsnorm_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_post_add_rmsnorm_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_qk_prep_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_qk_prep_onepass_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_split_f16", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_split_i8", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_split_masked_f16", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_split_masked_i8", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_combine_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_tiled_f16", .max_vgprs = "224", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_tiled_i8", .max_vgprs = "224", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_tiled_nowmma_f16", .max_vgprs = "208", .forbid_insns = &.{ "flat_load_|flat_store_", WMMA_F16 }, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_tiled_nowmma_i8", .max_vgprs = "208", .forbid_insns = &.{ "flat_load_|flat_store_", WMMA_F16 }, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_tiled_split_f16", .max_vgprs = "224", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_tiled_split_i8", .max_vgprs = "224", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_tiled_split_nowmma_f16", .max_vgprs = "208", .forbid_insns = &.{ "flat_load_|flat_store_", WMMA_F16 }, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_tiled_split_nowmma_i8", .max_vgprs = "208", .forbid_insns = &.{ "flat_load_|flat_store_", WMMA_F16 }, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_tiled_bq8_f16", .max_vgprs = "256", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_tiled_bq8_i8", .max_vgprs = "256", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_tiled_split_bq8_f16", .max_vgprs = "256", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_tiled_split_bq8_i8", .max_vgprs = "256", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_glimmer_attn_prefill_i8_sdot4", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_prefill_split_i8_sdot4", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_swiglu_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_logit_scale_softcap_f32", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_embed_gather_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_rmsnorm_quant_fq4", .max_vgprs = "64", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_glimmer_post_add_rmsnorm_quant_fq4", .max_vgprs = "80", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_glimmer_swiglu_quant_fq4", .max_vgprs = "80", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_glimmer_rmsnorm_fwht_quant_i8", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_post_add_rmsnorm_fwht_quant_i8", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_swiglu_strip_fwht_quant_i8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_pack_aux_f16", .max_vgprs = "32", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/glimmer/glimmer_rkv_attn.hip", "glimmer_rkv_attn", isa_audit_step, &.{
        .{ .name = "hix2_glimmer_qk_prep_rkv", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_split_rkv_8b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_split_rkv_6b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_split_rkv_5b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_split_rkv_4b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_split_rkv_hi4", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{if (std.mem.startsWith(u8, gpu_arch, "gfx103")) DOT8_I4 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_prefill_rkv_8b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_prefill_split_rkv_8b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_prefill_rkv_6b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_prefill_split_rkv_6b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_prefill_rkv_5b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_prefill_split_rkv_5b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_prefill_rkv_4b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_prefill_split_rkv_4b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_prefill_rkv_hi4", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_glimmer_attn_prefill_split_rkv_hi4", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/lfm3/lfm3_vision.hip", "lfm3_vision", isa_audit_step, &.{
        .{ .name = "hix2_lfm3_vconv_f16", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_vqk_prep_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_vattn_f16", .max_vgprs = "208", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_lfm3_nv12_to_rgb", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_resize_h", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_resize_v_patchify", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/lfm3/lfm3_audio.hip", "lfm3_audio", isa_audit_step, &.{
        .{ .name = "hix2_lfm3_mel_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_ds_in_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_ds_dw_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_ds_flatten_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_aqk_prep_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_aattn_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_depth_z_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_codebook_sum_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_lfm3_repeat_rows_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/mistral5/mistral5_ops.hip", "mistral5_ops", isa_audit_step, &.{
        .{ .name = "hix2_mistral5_wide_embed_init_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_wide_embed_init_i8", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_embed_inject_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_wide_read_rmsnorm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_wide_read_rmsnorm_fwht_i8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_wide_write_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_wide_write_steered_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_vec_add_f32", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_wide_write_v4_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_clamped_relu2_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_clamped_relu2_fwht_i8", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_layernorm_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_rmsnorm_add_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_mtp_prep_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_gdp_conv4_silu_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_gdp_conv4_silu_banked_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_gdp_conv4_silu_2d_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_gdp_conv_state_commit_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_gdp_conv4_silu_batch_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_gdp_step_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_gdp_step_banked_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_gdp_step_split_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_gdp_prefill_prep_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_gdp_step_prefill_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_gdp_norm_gate_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_kv_commit_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_kv_commit_i8", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        // idx_scores: b128-vectorized LDS tiles keep 8 Q rows in flight (~66 VGPRs). The CTA is LDS-limited to
        // 2 CTAs/CU (16 waves/CU = 8 waves/SIMD), so any budget <= 128 VGPRs costs no occupancy.
        .{ .name = "hix2_mistral5_dsa_idx_scores_f16", .max_vgprs = "80", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_idx_scores_i8", .max_vgprs = "80", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_idx_topk_select", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_decode_splitk_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_decode_splitk_i8", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_decode_4h_f16", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_decode_4h_i8", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_reduce_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_prefill_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_prefill_i8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_kv_resolve_meta", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_kv_copy_misses", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_sigmoid_topk_route", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_mxfp_moe_sort_1cta", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_moe_weighted_reduce_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/mistral5/mistral5_rkv_dsa.hip", "mistral5_rkv_dsa", isa_audit_step, &.{
        .{ .name = "hix2_mistral5_dsa_kv_commit_rkv", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_idx_scores_rkv_8b", .max_vgprs = "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_idx_scores_rkv_6b", .max_vgprs = "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_idx_scores_rkv_5b", .max_vgprs = "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_idx_scores_rkv_4b", .max_vgprs = "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_decode_rkv_8b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_prefill_rkv_8b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_decode_rkv_6b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_prefill_rkv_6b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_decode_rkv_5b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_prefill_rkv_5b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_decode_rkv_4b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_prefill_rkv_4b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_decode_rkv_hi4", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{if (std.mem.startsWith(u8, gpu_arch, "gfx103")) DOT8_I4 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_dsa_mqa_prefill_rkv_hi4", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{if (std.mem.startsWith(u8, gpu_arch, "gfx103")) DOT8_I4 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/mistral5/mistral5_vision.hip", "mistral5_vision", isa_audit_step, &.{
        .{ .name = "hix2_mistral5_nv12_to_rgb", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_resize_h", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_resize_v_patchify", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_vit_rmsnorm_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_vit_gemm_f16", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_vit_qkv_rope_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_vit_attn_f16", .max_vgprs = if (is_rdna3) "216" else "160", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_vit_swiglu_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mistral5_vit_patch_merge_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_ple.hip", "qwen4_ple", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_ple_gate_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_ple_conv_add_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_ple_conv_update_state_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_ple_conv_add_banked_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_ple_kv_proj_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_gdn.hip", "qwen4_gdn", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_gdn_conv_silu_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_conv_silu_banked_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_conv_silu_2d_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_conv_state_commit_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_step_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_recurrence_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_recurrence_nt_f32", .max_vgprs = "64", .require_insns = &.{"global_store_.*slc"}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_recurrence_batched_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_recurrence_batched_nt_f32", .max_vgprs = "64", .require_insns = &.{"global_store_.*slc"}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_recurrence_banked_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_recurrence_banked_nt_f32", .max_vgprs = "64", .require_insns = &.{"global_store_.*slc"}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_norm_gate_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_norm_gate_fwht_i8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_rec_norm_gate_fwht_i8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_rec_norm_gate_fwht_nt_i8", .max_vgprs = "64", .require_insns = &.{"global_store_.*slc"}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_rec_norm_gate_fwht_banked_i8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_rec_norm_gate_fwht_banked_nt_i8", .max_vgprs = "64", .require_insns = &.{"global_store_.*slc"}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_chunk_prep_16_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_chunk_prep_32_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_chunk_scan_16_f32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_chunk_scan_16_nt_f32", .max_vgprs = "64", .require_insns = &.{"global_store_.*slc"}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        // lds=29088B hard-caps chunk_scan_32 to 2 CTAs/CU (4w/simd) on RDNA1/2/3;
        // 128 VGPRs keeps full occupancy with 0 spills while unlocking single-pass
        // WQ@S^T + unrolled dot2 outer product (322.9 us vs 359.7 us clamped at 80).
        .{ .name = "hix2_qwen4_gdn_chunk_scan_32_f32", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_gdn_chunk_scan_32_nt_f32", .max_vgprs = "128", .require_insns = &.{"global_store_.*slc"}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_qsa.hip", "qwen4_qsa", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_qsa_prep_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_prep_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_prep_commit_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_prep_prefill_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_ring_commit_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_ring_commit_banked_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_topk", .max_vgprs = "64", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        // RDNA1/2 BM=128xBN=128 (33.8 KiB LDS) already caps at 1 CTA/CU (4w/SIMD), so <=176 VGPRs is occupancy-neutral.
        .{ .name = "hix2_qwen4_qsa_idx_score_gemm", .max_vgprs = if (is_rdna3) "128" else "176", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_score_decode_f16", .max_vgprs = "64", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_idx_topk_select", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_split_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_f16", .max_vgprs = if (is_rdna3) "256" else "160", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_br1_wmma_f16", .max_vgprs = if (is_rdna3) "256" else "64", .require_insns = if (is_rdna3) &.{WMMA_F16} else &.{}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_split_f16", .max_vgprs = if (is_rdna3) "256" else "160", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_bm16_f16", .max_vgprs = if (is_rdna3) "256" else "160", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_bm16_split_f16", .max_vgprs = if (is_rdna3) "256" else "160", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_bm16_p1_f16", .max_vgprs = if (is_rdna3) "256" else "128", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_bm16_p1_br4_128t_f16", .max_vgprs = if (is_rdna3) "64" else "128", .require_insns = if (is_rdna3) &.{} else &.{"v_dot4"}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_bm16_p1_split_f16", .max_vgprs = if (is_rdna3) "256" else "128", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_reduce_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_spotlight_lse_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_qwen4_spotlight_accum_f16", .max_vgprs = "80", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_qwen4_qsa_attn_tree_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_rkv_qsa.hip", "qwen4_rkv_qsa", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_qsa_prep_rkv", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_rkv_8b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_split_rkv_8b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_rkv_6b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_split_rkv_6b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_rkv_5b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_split_rkv_5b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_rkv_4b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_split_rkv_4b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_rkv_hi4", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{if (std.mem.startsWith(u8, gpu_arch, "gfx103")) DOT8_I4 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_split_rkv_hi4", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{if (std.mem.startsWith(u8, gpu_arch, "gfx103")) DOT8_I4 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_rkv_8b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_split_rkv_8b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_rkv_6b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_split_rkv_6b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_rkv_5b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_split_rkv_5b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_rkv_4b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_split_rkv_4b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_rkv_hi4", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_attn_prefill_split_rkv_hi4", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/hy41/hy41_fp8_b128.hip", "hy41_fp8_b128", isa_audit_step, &.{
        .{ .name = "hix2_hy41_fp8_b128_gemv", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_hy41_fp8_b128_gemm", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_hy41_fp8_b128_gemm_bm64n64", .max_vgprs = if (is_rdna3) "144" else "96", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT4_I8} },
        .{ .name = "hix2_hy41_fp8_b128_lmhead", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/hy41/hy41_i4_g128.hip", "hy41_i4_g128", isa_audit_step, &.{
        .{ .name = "hix2_hy41_i4_g128_gemv", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_hy41_i4_g128_moe_gate_up_swiglu", .max_vgprs = "80", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_hy41_i4_g128_moe_down_accum", .max_vgprs = "80", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_hy41_moe_group_local", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_i4_g128_moe_gate_up_grouped", .max_vgprs = if (is_rdna3) "200" else "136", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_hy41_i4_g128_moe_down_grouped", .max_vgprs = "112", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_hy41_i4_g128_moe_down_reduce", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_moe_router_topk16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_i4_quant_x_g128", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_i4_g128_moe_gate_up_sdot4", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT4_I8} },
        .{ .name = "hix2_hy41_i4_g128_moe_down_sdot4", .max_vgprs = if (is_rdna3) "112" else "112", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT4_I8} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/hy41/hy41_ihc.hip", "hy41_ihc", isa_audit_step, &.{
        .{ .name = "hix2_hy41_ihc_pre_mix", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_ihc_post_add", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_ihc_head_collapse", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/hy41/hy41_mla.hip", "hy41_mla", isa_audit_step, &.{
        .{ .name = "hix2_hy41_mrope_interleaved_tail64", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_mla_absorb_q", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_mla_sparse_attn", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_mla_sparse_attn_split", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_mla_sparse_attn_reduce", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_mla_proj_gate", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_mla_absorb_q_bm64n64", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_hy41_mla_proj_gate_bm64n64", .max_vgprs = "112", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT4_I8} },
        .{ .name = "hix2_hy41_mla_swa_attn_bm8_i8", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT4_I8} },
        .{ .name = "hix2_hy41_mla_swa_prep_q_i8", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_mla_swa_prep_kv_i8", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_mla_swa_qk_sdot4", .max_vgprs = if (is_rdna3) "160" else "144", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT4_I8} },
        .{ .name = "hix2_hy41_mla_swa_softmax_p8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_mla_swa_pv_sdot4", .max_vgprs = "112", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT4_I8} },
        .{ .name = "hix2_hy41_mla_sparse_attn_h8_i8", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT4_I8} },
        .{ .name = "hix2_hy41_rmsnorm", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/hy41/hy41_indexer.hip", "hy41_indexer", isa_audit_step, &.{
        .{ .name = "hix2_hy41_indexer_pool_gated", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_indexer_score_16h", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_hy41_indexer_score_16h_bm16", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT4_I8} },
        .{ .name = "hix2_hy41_indexer_select_groups", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/hy41/hy41_engram.hip", "hy41_engram", isa_audit_step, &.{
        .{ .name = "hix2_hy41_engram_head_norm_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_engram_gated_update", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_engram_bcast4_u4", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/hy41/hy41_dfly21.hip", "hy41_dfly21", isa_audit_step, &.{
        .{ .name = "hix2_hy41_dfly_fuse012", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_dfly_lc_swiglu_i4", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_hy41_dfly_lc_add_logits_i4", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_hy41_dfly_confidence", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/hy41/hy41_dense.hip", "hy41_dense", isa_audit_step, &.{
        .{ .name = "hix2_hy41_bf16_gemv", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_bf16_gemm_bm64n64", .max_vgprs = if (is_rdna3) "112" else "96", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT4_I8} },
        .{ .name = "hix2_hy41_embed_gather_bf16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_swiglu_plain", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_add_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_kv_store", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_argmax_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_split_pair_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/hy41/hy41_i8_gemm.hip", "hy41_i8_gemm", isa_audit_step, &.{
        .{ .name = "hix2_hy41_quant_x_row", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_quant_w_bf16_row", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_quant_w_fp8_b128_row", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hy41_i8_row_gemm_128x128", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"}, .require_insns = &.{DOT4_I8} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_qsa_ws.hip", "qwen4_qsa_ws", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_qsa_tail_union_warmup", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_miss_plan", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_qsa_kvstream.hip", "qwen4_qsa_kvstream", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_qsa_kv_resolve_meta", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_kv_copy_misses", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_kv_stage_copy", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_qsa_kv_reset_ring", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_moe.hip", "qwen4_moe", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_router_topk8_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_router_topk8_f32_chain", .max_vgprs = "64", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_router_logits_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_router_select_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_router_select_batch_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_combine_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_combine_ep_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_combine_f16_chain", .max_vgprs = "64", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_combine_ep_f16_chain", .max_vgprs = "64", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_unrot_combine_ep_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_hc_combine_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_hc_combine_norm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_hc_combine_norm_prefill_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_embed_int8_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_embed_int8_f16_chain", .max_vgprs = "40", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_sort_hist", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_sort_scatter", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_sort_tiles_1cta", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_moe_group_small_m", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{
            .name = "hix2_qwen4_moe_unrot_swiglu_fwht_i8",
            .max_vgprs = "64",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_moe_unrot_swiglu_fwht_v6_i8",
            .max_vgprs = "64",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{ .name = "hix2_qwen4_cpu_tail_merge_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{
            .name = "hix2_qwen4_cpu_tail_fallback_quant",
            .max_vgprs = "64",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_cpu_tail_fallback_swiglu",
            .max_vgprs = "64",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_cpu_tail_fallback_post",
            .max_vgprs = "48",
            .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_mtp.hip", "qwen4_mtp", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_mtp_gemma_rmsnorm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_broadcast_add_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_swiglu_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_moe_gate_up_swiglu_f16", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_moe_down_f16", .max_vgprs = "48", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_dense_w8a16", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_dense_w8a16_prefill", .max_vgprs = "96", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_moe_gate_up_swiglu_w8a16", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_moe_down_w8a16", .max_vgprs = "48", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_q4_lm_argmax_part", .max_vgprs = "64", .require_insns = &.{ DOT4_I8, "v_perm_b32", "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_q4_lm_argmax_part_h8k", .max_vgprs = "64", .require_insns = &.{ DOT4_I8, "v_perm_b32", "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_embed_gemma_norm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_dense_gate_up_swiglu_w8a16", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_mtp_megakernel.hip", "qwen4_mtp_megakernel", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_mtp_draft_mega", .max_vgprs = "96", .require_insns = &.{ DOT2_F16, DOT4_I8, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_mtp_draft_mega_tp", .max_vgprs = "96", .require_insns = &.{ DOT2_F16, DOT4_I8, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/dflash2.hip", "dflash2", isa_audit_step, &.{
        .{ .name = "hix2_dflash2_hc_mean_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_embed_rmsnorm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_rmsnorm_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_add_rmsnorm_f32_to_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_w8_gemm", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_f16_gemm", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_grouped_conv_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_conv_add_rmsnorm_f32_to_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_conv_w8_gemm", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_conv_f16_gemm", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_ctx_kv_prep_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_qk_prep_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_attn_f16", .max_vgprs = "48", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_swiglu_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_topk16_part_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_topk16_final_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_score_edges_f32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_selector_walk", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_tp_bcast_f16", .max_vgprs = "48", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_tp_topk16_merge_f32", .max_vgprs = "48", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_hc_mean_f16_chain", .max_vgprs = "48", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_embed_rmsnorm_f16_chain", .max_vgprs = "64", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_rmsnorm_f16_chain", .max_vgprs = "64", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_add_rmsnorm_f32_to_f16_chain", .max_vgprs = "64", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_w8_gemm_chain", .max_vgprs = "80", .require_insns = &.{ DOT2_F16, "global_load_.*slc", "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_f16_gemm_chain", .max_vgprs = "80", .require_insns = &.{ DOT2_F16, "global_load_.*slc", "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_grouped_conv_f16_chain", .max_vgprs = "64", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_ctx_kv_prep_f16_chain", .max_vgprs = "64", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_qk_prep_f16_chain", .max_vgprs = "64", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_attn_f16_chain", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_swiglu_f16_chain", .max_vgprs = "40", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_topk16_part_f32_chain", .max_vgprs = "64", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_topk16_final_f32_chain", .max_vgprs = "64", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_score_edges_f32_chain", .max_vgprs = "64", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dflash2_selector_walk_chain", .max_vgprs = "48", .require_insns = &.{ "s_dcache_inv", "s_sleep" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_vision.hip", "qwen4_vision", isa_audit_step, &.{
        .{ .name = "hix2_qwen4_vit_gemm_f16", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_vit_pos_add_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_vit_qkv_rope_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_vit_attn_f16", .max_vgprs = if (is_rdna3) "216" else "160", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_qwen4_embed_inject_f16", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_megakernel.hip", "qwen4_megakernel", isa_audit_step, &.{
        .{
            .name = "hix2_qwen4_decode_megakernel",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_decode_megakernel_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_decode_megakernel_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_decode_megakernel_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_decode_megakernel_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_decode_megakernel_v6_tp_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_decode_megakernel_fitq2",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_decode_megakernel_fitq2_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_verify_megakernel.hip", "qwen4_verify_megakernel", isa_audit_step, &.{
        .{
            .name = "hix2_qwen4_verify_megakernel",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_megakernel_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_megakernel_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_megakernel_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_megakernel_v6_tp_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_attn_slice_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_attn_slice_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_v6_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_v6_tp_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_v6_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_v6_tp_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_v6_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_v6_tp_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_megakernel_v6_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_megakernel_v6_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_megakernel_v6_tp_prof_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_attn_slice_v6_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_attn_slice_v6_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_v6_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_v6_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_v6_prof_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_v6_tp_prof_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_v6_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_v6_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_v6_prof_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_v6_tp_prof_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_v6_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_v6_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_v6_prof_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_v6_tp_prof_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_verify_moe.hip", "qwen4_verify_moe", isa_audit_step, &.{
        .{
            .name = "hix2_qwen4_verify_moe_layer_v6",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_v6_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_v6_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_v6_tp_prof",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_v6_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_v6_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_v6_prof_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_v6_tp_prof_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_fitq2_slice.hip", "qwen4_fitq2_slice", isa_audit_step, &.{
        .{
            .name = "hix2_qwen4_verify_gdn_slice_fitq2",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_fitq2_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_fitq2_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_fitq2_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_fitq2",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_fitq2_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_fitq2_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_fitq2_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_fitq2",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_fitq2_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_fitq2_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_fitq2_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_fitq2_verify_moe.hip", "qwen4_fitq2_verify_moe", isa_audit_step, &.{
        .{
            .name = "hix2_qwen4_verify_moe_layer_fitq2",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_fitq2_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_fitq2_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_fitq2_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "ds_bpermute_b32", "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_hi2v7_slice.hip", "qwen4_hi2v7_slice", isa_audit_step, &.{
        .{
            .name = "hix2_qwen4_verify_gdn_slice_hi2v7",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_hi2v7_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_hi2v7_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_gdn_slice_hi2v7_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_hi2v7",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_hi2v7_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_hi2v7_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_qsa_slice_hi2v7_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_hi2v7",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_hi2v7_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_hi2v7_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_lm_slice_hi2v7_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/qwen4/qwen4_hi2v7_verify_moe.hip", "qwen4_hi2v7_verify_moe", isa_audit_step, &.{
        .{
            .name = "hix2_qwen4_verify_moe_layer_hi2v7",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_hi2v7_tp",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_hi2v7_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
        .{
            .name = "hix2_qwen4_verify_moe_layer_hi2v7_tp_m8",
            .max_vgprs = if (is_rdna3) "144" else "128",
            .require_insns = &.{ DOT2_F16, DOT4_I8, "global_atomic_add|flat_atomic_add" },
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/inkling2/inkling2_glue.hip", "inkling2_glue", isa_audit_step, &.{
        .{ .name = "hix2_attn_res_f32", .max_vgprs = "64" },
        .{ .name = "hix2_msg_gate_down_f32", .max_vgprs = "48", .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_msg_gate_mix_f32", .max_vgprs = "48" },
        .{ .name = "hix2_sconv_f32", .max_vgprs = "48" },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/inkling2/inkling2_attn.hip", "inkling2_attn", isa_audit_step, &.{
        .{ .name = "hix2_kv_prep_f16", .max_vgprs = "64" },
        .{ .name = "hix2_rel_attn_decode_f16", .max_vgprs = "64", .require_insns = &.{DOT2_F16} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/inkling2/inkling2_moe_ops.hip", "inkling2_moe_ops", isa_audit_step, &.{
        .{ .name = "hix2_moe_router_topk8_f32", .max_vgprs = "48" },
        .{ .name = "hix2_softcapped_swiglu_f16", .max_vgprs = "32" },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/inkling2/inkling2_paged_attn.hip", "inkling2_paged_attn", isa_audit_step, &.{
        .{ .name = "hix2_kv_prep_paged_f16", .max_vgprs = "64" },
        .{ .name = "hix2_rel_attn_split_paged", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, DOT4_I8 } },
        .{ .name = "hix2_rel_attn_split_reduce", .max_vgprs = "32" },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/inkling2/inkling2_megakernel.hip", "inkling2_megakernel", isa_audit_step, &.{
        .{ .name = "hix2_decode_megakernel", .max_vgprs = "128", .require_insns = &.{ DOT2_F16, DOT4_I8, "v_perm_b32", "global_atomic_add|flat_atomic_add", "buffer_load_dwordx4|buffer_load_b128" } },
    });

    // Phase 3 Prefill Modules
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/dense_gemm.hip", "dense_gemm", isa_audit_step, &.{
        .{ .name = "hix2_dense_gemm_128x128", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_64x128", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_64x64", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_32x64", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_64x128_sk", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_64x64_sk", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_32x64_sk", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16} },
        .{ .name = "hix2_dense_gemm_sk_reduce", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/hi2_prefill_a8.hip", "hi2_prefill_a8", isa_audit_step, &.{
        .{ .name = "hix2_moe_router_topk8_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_moe_router_logits_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_moe_router_logits_bm64_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_moe_router_select_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_moe_sort_tiles_prefill", .max_vgprs = "64" },
        .{ .name = "hix2_moe_fwht_i8_prefill", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_moe_prefill_a8_v8", .max_vgprs = "256", .require_insns = if (is_rdna3) &.{ WMMA_IU8, "v_perm_b32" } else &.{ DOT4_I8, "v_perm_b32" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_moe_prefill_a8_bm16", .max_vgprs = "128", .require_insns = if (is_rdna3) &.{ WMMA_IU8, "v_perm_b32" } else &.{ DOT4_I8, "v_perm_b32" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    var ggml_audit_specs: [2 + 6 * 10]KernelAuditSpec = undefined;
    ggml_audit_specs[0] = .{
        .name = "hix2_ggml_quant_a8",
        .max_vgprs = "48",
        .require_insns = &.{DOT4_I8},
        .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_" },
    };
    ggml_audit_specs[1] = .{
        .name = "hix2_ggml_splitk_reduce",
        .max_vgprs = "48",
        .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_" },
    };
    const ggml_kinds = [_]struct { name: []const u8, needs_perm: bool }{
        .{ .name = "iq4_nl", .needs_perm = true },
        .{ .name = "iq4_xs", .needs_perm = true },
        .{ .name = "q4_k", .needs_perm = false },
        .{ .name = "q5_k", .needs_perm = false },
        .{ .name = "q6_k", .needs_perm = false },
        .{ .name = "q8_0", .needs_perm = false },
    };
    inline for (ggml_kinds, 0..) |k, ki| {
        const base = 2 + ki * 10;
        const req_dot: []const []const u8 = if (k.needs_perm)
            (if (is_rdna3) &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" } else &.{ "v_perm_b32", DOT4_I8 })
        else
            (if (is_rdna3) &.{ DOT4_I8, "global_load_.*slc" } else &.{DOT4_I8});
        const req_gemm: []const []const u8 = if (k.needs_perm)
            (if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8 } else &.{ "v_perm_b32", DOT4_I8 })
        else
            (if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8});
        ggml_audit_specs[base + 0] = .{
            .name = comptime std.fmt.comptimePrint("hix2_ggml_{s}_gemv_a8", .{k.name}),
            .max_vgprs = "64",
            .require_insns = req_dot,
            .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_" },
        };
        ggml_audit_specs[base + 1] = .{
            .name = comptime std.fmt.comptimePrint("hix2_ggml_{s}_gemv_a8_cta_sk4", .{k.name}),
            .max_vgprs = if (is_rdna3) "80" else "64",
            .require_insns = req_dot,
            .forbid_insns = &.{"flat_load_|flat_store_"},
        };
        ggml_audit_specs[base + 2] = .{
            .name = comptime std.fmt.comptimePrint("hix2_ggml_{s}_gemv_a8_grouped", .{k.name}),
            .max_vgprs = if (is_rdna3) "80" else "64",
            .require_insns = req_dot,
            .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_" },
        };
        ggml_audit_specs[base + 3] = .{
            .name = comptime std.fmt.comptimePrint("hix2_ggml_{s}_gemv_a8_cta_sk4_grouped", .{k.name}),
            .max_vgprs = "96",
            .require_insns = req_dot,
            .forbid_insns = &.{"flat_load_|flat_store_"},
        };
        ggml_audit_specs[base + 4] = .{
            .name = comptime std.fmt.comptimePrint("hix2_ggml_{s}_gemm_a8", .{k.name}),
            .max_vgprs = if (is_rdna3) "128" else "112",
            .require_insns = req_gemm,
            .forbid_insns = &.{"flat_load_|flat_store_"},
        };
        ggml_audit_specs[base + 5] = .{
            .name = comptime std.fmt.comptimePrint("hix2_ggml_{s}_gemm_a8_splitk", .{k.name}),
            .max_vgprs = if (is_rdna3) "128" else "112",
            .require_insns = req_gemm,
            .forbid_insns = &.{"flat_load_|flat_store_"},
        };
        ggml_audit_specs[base + 6] = .{
            .name = comptime std.fmt.comptimePrint("hix2_ggml_{s}_gemm_a8_bm16", .{k.name}),
            .max_vgprs = if (is_rdna3) "128" else "112",
            .require_insns = req_gemm,
            .forbid_insns = &.{"flat_load_|flat_store_"},
        };
        ggml_audit_specs[base + 7] = .{
            .name = comptime std.fmt.comptimePrint("hix2_ggml_{s}_gemm_a8_bm16_splitk", .{k.name}),
            .max_vgprs = if (is_rdna3) "128" else "112",
            .require_insns = req_gemm,
            .forbid_insns = &.{"flat_load_|flat_store_"},
        };
        ggml_audit_specs[base + 8] = .{
            .name = comptime std.fmt.comptimePrint("hix2_ggml_{s}_gemm_a8_bm64", .{k.name}),
            .max_vgprs = if (is_rdna3) "128" else "112",
            .require_insns = req_gemm,
            .forbid_insns = &.{"flat_load_|flat_store_"},
        };
        ggml_audit_specs[base + 9] = .{
            .name = comptime std.fmt.comptimePrint("hix2_ggml_{s}_gemm_a8_bm64_splitk", .{k.name}),
            .max_vgprs = if (is_rdna3) "128" else "112",
            .require_insns = req_gemm,
            .forbid_insns = &.{"flat_load_|flat_store_"},
        };
    }
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/ggml_quant.hip", "ggml_quant", isa_audit_step, &ggml_audit_specs);

    const fitq2_codecs = [_][]const u8{
        "fq0p5", "fq0p75", "fq1", "fq1p25",
        "fq1p5", "fq1p75", "fq2", "fq2p5",
        "fq3",   "fq3p5",  "fq4", "fq4p5",
        "fq5",   "fq5p5",  "fq6", "v2_plain8",
        "v4_lo", "v4_hi",
    };
    const fitq2_bn128_codecs = [_][]const u8{
        "fq1p75",    "fq2",   "fq2p5", "fq3",   "fq3p5",
        "fq4",       "fq4p5", "fq5",   "fq5p5", "fq6",
        "v2_plain8", "v4_lo", "v4_hi",
    };
    const fitq2_decode_i8_codecs = [_][]const u8{
        "fq0p5", "fq0p75", "fq1", "fq1p25",
        "fq1p5", "fq1p75", "fq2", "fq2p5",
        "fq3",   "fq3p5",  "fq4", "fq4p5",
        "fq5",   "fq5p5",  "fq6", "v4_lo",
        "v4_hi",
    };
    const fitq2_fixed_audits = 8;
    const fitq_codecs = [_][]const u8{ "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "plain8" };
    var fitq2_audit_specs: [fitq2_fixed_audits + fitq2_codecs.len * 12 + 6 + fitq2_bn128_codecs.len * 2 + fitq2_decode_i8_codecs.len + 2 + 5 + fitq_codecs.len * 10 + 7]KernelAuditSpec = undefined;
    fitq2_audit_specs[0] = .{
        .name = "hix2_fitq2_quant_a8_blk128",
        .max_vgprs = "64",
        .max_sgprs = "92",
        .require_insns = &.{DOT4_I8},
        .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
    };
    fitq2_audit_specs[1] = .{
        .name = "hix2_fitq2_swiglu_quant_a8_blk128",
        .max_vgprs = "80",
        .max_sgprs = "92",
        .require_insns = &.{DOT4_I8},
        .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
    };
    fitq2_audit_specs[2] = .{
        .name = "hix2_fitq2_unrot_out",
        .max_vgprs = "48",
        .max_sgprs = "92",
        .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
    };
    fitq2_audit_specs[3] = .{
        .name = "hix2_fitq2_moe_unrot_reduce",
        .max_vgprs = "64",
        .max_sgprs = "92",
        .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
    };
    fitq2_audit_specs[4] = .{
        .name = "hix2_fitq2_splitk_reduce",
        .max_vgprs = "48",
        .max_sgprs = "92",
        .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_" },
    };
    fitq2_audit_specs[5] = .{
        .name = "hix2_fitq2_swiglu_quant_a8_blk128_dual",
        .max_vgprs = "80",
        .max_sgprs = "92",
        .require_insns = &.{DOT4_I8},
        .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
    };
    fitq2_audit_specs[6] = .{
        .name = "hix2_fitq2_splitk_reduce_unrot",
        .max_vgprs = "48",
        .max_sgprs = "92",
        .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
    };
    fitq2_audit_specs[7] = .{
        .name = "hix2_fitq2_clamped_swiglu_quant_a8_blk128",
        .max_vgprs = "80",
        .max_sgprs = "92",
        .require_insns = &.{DOT4_I8},
        .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
    };
    inline for (fitq2_codecs, 0..) |fc, fi| {
        const base = fitq2_fixed_audits + fi * 12;
        const is_v4_split = comptime (std.mem.eql(u8, fc, "v4_lo") or std.mem.eql(u8, fc, "v4_hi"));
        const req_dot: []const []const u8 = if (is_rdna3) &.{ DOT4_I8, "global_load_.*slc" } else &.{DOT4_I8};
        const req_gemm: []const []const u8 = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8};
        const gemm_vgprs = if (is_v4_split and is_rdna3) "144" else if (is_v4_split) "128" else "122";
        const gemv_vgprs = if (is_v4_split) (if (is_rdna3) "80" else "64") else "80";
        const grp_vgprs = if (is_v4_split) "80" else "90";
        fitq2_audit_specs[base + 0] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemv_a8",
            .max_vgprs = gemv_vgprs,
            .max_sgprs = "92",
            .require_insns = req_dot,
            .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 1] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemv_a8_cta_sk4",
            .max_vgprs = gemv_vgprs,
            .max_sgprs = "92",
            .require_insns = req_dot,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 2] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemv_a8_grouped",
            .max_vgprs = grp_vgprs,
            .max_sgprs = "92",
            .require_insns = req_dot,
            .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 3] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemv_a8_cta_sk4_grouped",
            .max_vgprs = grp_vgprs,
            .max_sgprs = "92",
            .require_insns = req_dot,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 4] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemm_a8",
            .max_vgprs = gemm_vgprs,
            .max_sgprs = "92",
            .require_insns = req_gemm,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 5] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemm_a8_splitk",
            .max_vgprs = gemm_vgprs,
            .max_sgprs = "92",
            .require_insns = req_gemm,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 6] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemm_a8_bm16",
            .max_vgprs = gemm_vgprs,
            .max_sgprs = "92",
            .require_insns = req_gemm,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 7] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemm_a8_bm16_splitk",
            .max_vgprs = gemm_vgprs,
            .max_sgprs = "92",
            .require_insns = req_gemm,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 8] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemm_a8_bm64",
            .max_vgprs = gemm_vgprs,
            .max_sgprs = "92",
            .require_insns = req_gemm,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 9] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemm_a8_bm64_splitk",
            .max_vgprs = gemm_vgprs,
            .max_sgprs = "92",
            .require_insns = req_gemm,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 10] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemv_a8_m4",
            .max_vgprs = gemv_vgprs,
            .max_sgprs = "92",
            .require_insns = req_dot,
            .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 11] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemv_a8_m8",
            .max_vgprs = grp_vgprs,
            .max_sgprs = "92",
            .require_insns = req_dot,
            .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
        };
    }
    const extra_m4_base = fitq2_fixed_audits + fitq2_codecs.len * 12;
    const req_dot_extra: []const []const u8 = if (is_rdna3) &.{ DOT4_I8, "global_load_.*slc" } else &.{DOT4_I8};
    inline for (.{ "v2_plain8", "v4_lo", "v4_hi" }, 0..) |fc, ei| {
        const eb = extra_m4_base + ei * 2;
        fitq2_audit_specs[eb + 0] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemv_a8_grouped_m4",
            .max_vgprs = if (is_rdna3) "80" else "64",
            .max_sgprs = "92",
            .require_insns = req_dot_extra,
            .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[eb + 1] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemv_a8_cta_sk4_grouped_m4",
            .max_vgprs = if (is_rdna3) "80" else "64",
            .max_sgprs = "92",
            .require_insns = req_dot_extra,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
    }
    const bn128_base = extra_m4_base + 6;
    const req_gemm_bn128: []const []const u8 = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8};
    inline for (fitq2_bn128_codecs, 0..) |fc, bi| {
        const bb = bn128_base + bi * 2;
        const bn128_vgprs = if (is_rdna3) "144" else "128";
        fitq2_audit_specs[bb + 0] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemm_a8_bm64_bn128",
            .max_vgprs = bn128_vgprs,
            .max_sgprs = "92",
            .require_insns = req_gemm_bn128,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[bb + 1] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_gemm_a8_bm64_bn128_splitk",
            .max_vgprs = bn128_vgprs,
            .max_sgprs = "92",
            .require_insns = req_gemm_bn128,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
    }
    // FITQ 2.0 two-pass decode_to_i8 + pure signed int8 GEMM.
    const twopass_base = bn128_base + fitq2_bn128_codecs.len * 2;
    inline for (fitq2_decode_i8_codecs, 0..) |fc, di| {
        fitq2_audit_specs[twopass_base + di] = .{
            .name = "hix2_fitq2_" ++ fc ++ "_decode_to_i8",
            .max_vgprs = "48",
            .max_sgprs = "64",
            .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
        };
    }
    const i8_gemm_base = twopass_base + fitq2_decode_i8_codecs.len;
    const i8_gemm_vgprs = if (is_rdna3) "144" else "112";
    fitq2_audit_specs[i8_gemm_base + 0] = .{
        .name = "hix2_fitq2_i8_gemm_a8_bm64_bn128",
        .max_vgprs = i8_gemm_vgprs,
        .max_sgprs = "108",
        .require_insns = req_gemm_bn128,
        .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
    };
    fitq2_audit_specs[i8_gemm_base + 1] = .{
        .name = "hix2_fitq2_i8_gemm_a8_bm64_bn128_splitk",
        .max_vgprs = i8_gemm_vgprs,
        .max_sgprs = "92",
        .require_insns = req_gemm_bn128,
        .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
    };
    // FITQ 1.x compatibility entry points (folded into unified fitq2_quant.hsaco).
    const fitq1_base = i8_gemm_base + 2;
    fitq2_audit_specs[fitq1_base + 0] = .{
        .name = "hix2_fitq_quant_a8",
        .max_vgprs = "64",
        .require_insns = &.{DOT4_I8},
        .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
    };
    fitq2_audit_specs[fitq1_base + 1] = .{
        .name = "hix2_fitq_swiglu_quant_a8",
        .max_vgprs = "80",
        .require_insns = &.{DOT4_I8},
        .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
    };
    fitq2_audit_specs[fitq1_base + 2] = .{
        .name = "hix2_fitq_unrot_out",
        .max_vgprs = "48",
        .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
    };
    fitq2_audit_specs[fitq1_base + 3] = .{
        .name = "hix2_fitq_moe_unrot_reduce",
        .max_vgprs = "64",
        .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
    };
    fitq2_audit_specs[fitq1_base + 4] = .{
        .name = "hix2_fitq_splitk_reduce",
        .max_vgprs = "48",
        .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_" },
    };
    inline for (fitq_codecs, 0..) |fc, fi| {
        const base = fitq1_base + 5 + fi * 10;
        const req_dot: []const []const u8 = if (is_rdna3) &.{ DOT4_I8, "global_load_.*slc" } else &.{DOT4_I8};
        const req_gemm: []const []const u8 = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8};
        fitq2_audit_specs[base + 0] = .{
            .name = comptime std.fmt.comptimePrint("hix2_fitq_{s}_gemv_a8", .{fc}),
            .max_vgprs = "80",
            .require_insns = req_dot,
            .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 1] = .{
            .name = comptime std.fmt.comptimePrint("hix2_fitq_{s}_gemv_a8_cta_sk4", .{fc}),
            .max_vgprs = "80",
            .require_insns = req_dot,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 2] = .{
            .name = comptime std.fmt.comptimePrint("hix2_fitq_{s}_gemv_a8_grouped", .{fc}),
            .max_vgprs = "96",
            .require_insns = req_dot,
            .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 3] = .{
            .name = comptime std.fmt.comptimePrint("hix2_fitq_{s}_gemv_a8_cta_sk4_grouped", .{fc}),
            .max_vgprs = "96",
            .require_insns = req_dot,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 4] = .{
            .name = comptime std.fmt.comptimePrint("hix2_fitq_{s}_gemm_a8", .{fc}),
            .max_vgprs = "128",
            .require_insns = req_gemm,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 5] = .{
            .name = comptime std.fmt.comptimePrint("hix2_fitq_{s}_gemm_a8_splitk", .{fc}),
            .max_vgprs = "128",
            .require_insns = req_gemm,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 6] = .{
            .name = comptime std.fmt.comptimePrint("hix2_fitq_{s}_gemm_a8_bm16", .{fc}),
            .max_vgprs = "128",
            .require_insns = req_gemm,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 7] = .{
            .name = comptime std.fmt.comptimePrint("hix2_fitq_{s}_gemm_a8_bm16_splitk", .{fc}),
            .max_vgprs = "128",
            .require_insns = req_gemm,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 8] = .{
            .name = comptime std.fmt.comptimePrint("hix2_fitq_{s}_gemm_a8_bm64", .{fc}),
            .max_vgprs = "128",
            .require_insns = req_gemm,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
        fitq2_audit_specs[base + 9] = .{
            .name = comptime std.fmt.comptimePrint("hix2_fitq_{s}_gemm_a8_bm64_splitk", .{fc}),
            .max_vgprs = "128",
            .require_insns = req_gemm,
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
    }
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/fitq2_grouped_wave32.hip", "fitq2_grouped_wave32", isa_audit_step, &.{
        .{ .name = "hix2_fitq2_v4_lo_grouped_wave32", .max_vgprs = "80", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/fitq2_plain8_wave32.hip", "fitq2_plain8_wave32", isa_audit_step, &.{
        .{ .name = "hix2_fitq2_plain8_wave32", .max_vgprs = "80", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/fitq2_bm16_wave32.hip", "fitq2_bm16_wave32", isa_audit_step, &.{
        .{ .name = "hix2_fitq2_v4_lo_bm16_wave32", .max_vgprs = "128", .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });
    const sk8_names = [_][]const u8{
        "hix2_fitq2_v4_lo_gemv_a8_m4_cta_sk8",
        "hix2_fitq2_v4_hi_gemv_a8_m4_cta_sk8",
        "hix2_fitq2_fq5_gemv_a8_m4_cta_sk8",
        "hix2_fitq2_fq6_gemv_a8_m4_cta_sk8",
    };
    inline for (sk8_names, 0..) |sk8_name, sk8_i| {
        fitq2_audit_specs[fitq2_audit_specs.len - 7 + sk8_i] = .{
            .name = sk8_name,
            .max_vgprs = "64",
            .max_sgprs = "80",
            .require_insns = &.{DOT4_I8},
            .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
        };
    }
    fitq2_audit_specs[fitq2_audit_specs.len - 3] = .{
        .name = "hix2_fitq2_v2_plain8_gemv_a8_r8_sk8",
        .max_vgprs = "32",
        .max_sgprs = "48",
        .require_insns = &.{DOT4_I8},
        .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
    };
    fitq2_audit_specs[fitq2_audit_specs.len - 2] = .{
        .name = "hix2_fitq2_v4_lo_gemm_a8_bm32_bn64",
        .max_vgprs = "64",
        .max_sgprs = "92",
        .require_insns = &.{DOT4_I8},
        .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
    };
    fitq2_audit_specs[fitq2_audit_specs.len - 1] = .{
        .name = "hix2_fitq2_v4_hi_gemm_a8_bm32_bn64",
        .max_vgprs = "64",
        .max_sgprs = "92",
        .require_insns = &.{DOT4_I8},
        .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" },
    };
    const fitq2_audit_slice = if (is_rdna3) fitq2_audit_specs[0 .. fitq2_audit_specs.len - 2] else &fitq2_audit_specs;
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/fitq2_quant.hip", "fitq2_quant", isa_audit_step, fitq2_audit_slice);

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/tmac_lut_emit.hip", "tmac_lut", isa_audit_step, &.{
        .{ .name = "hix2_tmac_gemv_k2", .max_vgprs = "64", .require_insns = &.{ "v_perm_b32", "ds_bpermute_b32", "global_load_.*slc" }, .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_tmac_gemv_k3", .max_vgprs = "64", .require_insns = &.{ "v_perm_b32", "ds_bpermute_b32", "global_load_.*slc" }, .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_tmac_gemv_k4", .max_vgprs = "64", .require_insns = &.{ "v_perm_b32", "ds_bpermute_b32", "global_load_.*slc" }, .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_tmac_gemm_m8", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{ "v_perm_b32", "ds_bpermute_b32", "global_load_.*slc" }, .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" } },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/fq4_quant.hip", "fq4_quant", isa_audit_step, &.{
        .{ .name = "hix2_fq4_embed_lookup", .max_vgprs = "32", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_fq4_quant_a8", .max_vgprs = "48", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_fq4_gemv_a8", .max_vgprs = "64", .require_insns = if (is_rdna3) &.{ DOT4_I8, "global_load_.*slc" } else &.{DOT4_I8}, .forbid_insns = &.{ "ds_write|ds_read", "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_fq4_gemv_a8_cta_sk4", .max_vgprs = "64", .require_insns = if (is_rdna3) &.{ DOT4_I8, "global_load_.*slc" } else &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_fq4_gemv_a8_k32", .max_vgprs = "64", .require_insns = if (is_rdna3) &.{ DOT4_I8, "global_load_.*slc" } else &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_fq4_gemv_a8_multi4_k32", .max_vgprs = "64", .require_insns = if (is_rdna3) &.{ DOT4_I8, "global_load_.*slc" } else &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_fq4_gemm_a8_nowmma", .max_vgprs = "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel", WMMA_IU8 } },
        .{ .name = "hix2_fq4_gemm_a8_wmma", .max_vgprs = "128", .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_fq4_gemm_a8_nowmma_k32", .max_vgprs = "128", .require_insns = if (is_rdna3) &.{ DOT4_I8, "global_load_.*slc" } else &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel", WMMA_IU8 } },
        .{ .name = "hix2_fq4_gemm_a8_wmma_k32", .max_vgprs = "160", .require_insns = if (is_rdna3) &.{ WMMA_IU8, "global_load_.*slc" } else &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_fq4_gemm_a8_wmma_128x128_k32", .max_vgprs = if (is_rdna3) "224" else "128", .require_insns = if (is_rdna3) &.{ WMMA_IU8, "global_load_.*slc" } else &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_fq4_gemm_a8_nowmma_multi4_k32", .max_vgprs = "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel", WMMA_IU8 } },
        .{ .name = "hix2_fq4_gemm_a8_wmma_multi4_k32", .max_vgprs = if (is_rdna3) "160" else "128", .require_insns = if (is_rdna3) &.{WMMA_IU8} else &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_fq4_gemm_a8_nowmma_m16_k32", .max_vgprs = "96", .require_insns = if (is_rdna3) &.{ DOT4_I8, "global_load_.*slc" } else &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel", WMMA_IU8 } },
        .{ .name = "hix2_fq4_gemm_a8_wmma_m16_k32", .max_vgprs = "96", .require_insns = if (is_rdna3) &.{ WMMA_IU8, "global_load_.*slc" } else &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_fq4_gemm_a8_nowmma_m16_multi4_k32", .max_vgprs = "96", .require_insns = if (is_rdna3) &.{ DOT4_I8, "global_load_.*slc" } else &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel", WMMA_IU8 } },
        .{ .name = "hix2_fq4_gemm_a8_wmma_m16_multi4_k32", .max_vgprs = "96", .require_insns = if (is_rdna3) &.{ WMMA_IU8, "global_load_.*slc" } else &.{DOT4_I8}, .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/hi2_prefill_a16.hip", "hi2_prefill_a16", isa_audit_step, &.{
        .{ .name = "hix2_moe_prefill_a16", .max_vgprs = if (is_rdna3) "256" else "128", .require_insns = if (is_rdna3) &.{ WMMA_F16, "v_perm_b32" } else &.{ DOT2_F16, "v_perm_b32" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/mxfp_gemm.hip", "mxfp_gemm", isa_audit_step, &.{
        .{ .name = "hix2_mxfp4_quant_act_i8", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp4_gemv_f16", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp4_gemv_cta_sk4_f16", .max_vgprs = if (is_rdna3) "80" else "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp4_w4a8_gemv", .max_vgprs = if (is_rdna3) "80" else "64", .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp4_gemm_f16", .max_vgprs = if (is_rdna3) "144" else "128", .require_insns = if (is_rdna3) &.{ WMMA_F16, "global_load_.*slc" } else &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp4_w4a8_gemm", .max_vgprs = if (is_rdna3) "144" else "128", .require_insns = if (is_rdna3) &.{ "v_perm_b32", WMMA_IU8, "global_load_.*slc" } else &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp4_moe_gemv_f16", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp4_moe_w4a8_gemv", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{ "v_perm_b32", DOT4_I8, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp4_moe_gemm_f16", .max_vgprs = if (is_rdna3) "144" else "128", .require_insns = if (is_rdna3) &.{ WMMA_F16, "global_load_.*slc" } else &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_w8a16_gemv", .max_vgprs = if (is_rdna3) "80" else "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_w8a8_gemv", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_w8a16_gemm", .max_vgprs = if (is_rdna3) "144" else "128", .require_insns = if (is_rdna3) &.{ WMMA_F16, "global_load_.*slc" } else &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_w8a8_gemm", .max_vgprs = if (is_rdna3) "144" else "128", .require_insns = if (is_rdna3) &.{ WMMA_F16, "global_load_.*slc" } else &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_moe_w8a16_gemv", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_moe_w8a8_gemv", .max_vgprs = if (is_rdna3) "112" else "96", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_moe_w8a16_gemm", .max_vgprs = if (is_rdna3) "144" else "128", .require_insns = if (is_rdna3) &.{ WMMA_F16, "global_load_.*slc" } else &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp4_gemm_64x128_f16", .max_vgprs = if (is_rdna3) "144" else "128", .require_insns = if (is_rdna3) &.{ WMMA_F16, "global_load_.*slc" } else &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_w8a16_gemm_64x128", .max_vgprs = if (is_rdna3) "192" else "128", .require_insns = if (is_rdna3) &.{ WMMA_F16, "global_load_.*slc" } else &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_w8a8_sdot4_gemm_64x128", .max_vgprs = "128", .require_insns = &.{ DOT4_I8, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp4_moe_gemm_32x128_f16", .max_vgprs = if (is_rdna3) "112" else "80", .require_insns = if (is_rdna3) &.{ WMMA_F16, "global_load_.*slc" } else &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_moe_w8a16_gemm_32x128", .max_vgprs = if (is_rdna3) "144" else "96", .require_insns = if (is_rdna3) &.{ WMMA_F16, "global_load_.*slc" } else &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp4_moe_gemm_16x128_f16", .max_vgprs = if (is_rdna3) "96" else "64", .require_insns = if (is_rdna3) &.{ WMMA_F16, "global_load_.*slc" } else &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_moe_w8a16_gemm_16x128", .max_vgprs = if (is_rdna3) "112" else "64", .require_insns = if (is_rdna3) &.{ WMMA_F16, "global_load_.*slc" } else &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp4_gemv_f16_m8", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_w8a16_gemv_m8", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_w8a16_gemv_m8_w1", .max_vgprs = if (is_rdna3) "80" else "64", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_w8a16_gemv_m8_16t", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{ DOT2_F16, "global_load_.*slc" }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_w13_swiglu_m8", .max_vgprs = if (is_rdna3) "120" else "96", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_w13_swiglu_m8_w1", .max_vgprs = if (is_rdna3) "112" else "96", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_mxfp8_wo_a_gemv", .max_vgprs = if (is_rdna3) "80" else "64", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    // DSpine2 b8 native Wave32 modules (gfx1011, gfx1030, gfx1100).
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dspine_body.hip", "dspine_body", isa_audit_step, &.{
        .{ .name = "d7_linear", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_norm", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_init_norm", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_slots", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_swiglu", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_mhc_dot", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_mhc_mix", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_collapse", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_post", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_route", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_expert", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_combine", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_rope", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_att_score", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_att_prob", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_att_value", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_core_pack", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_core", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_soft_tokens", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_message", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_lift", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_expert_in", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_expert_out", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_att_reduce", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_target_norm", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_target_gate", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_target_sum", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_hybrid", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_union", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_global_kv", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dspine_head.hip", "dspine_head", isa_audit_step, &.{
        .{ .name = "d7_pack", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_head", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_select", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dspine_tail.hip", "dspine_tail", isa_audit_step, &.{
        .{ .name = "d7_hnorm", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_hoist", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_enorm", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_gate", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_lookup", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_down", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_rescale", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_score", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_pick", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "d7_pick_scored", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/exlr8_emit.hip", "exlr8_quant", isa_audit_step, &.{
        .{ .name = "hix2_exlr8_dequant", .max_vgprs = if (is_rdna3) "96" else "80", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_exlr8_gemv", .max_vgprs = if (is_rdna3) "112" else "96", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_exlr8_gemm", .max_vgprs = if (is_rdna3) "144" else "128", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_exlr8_qheal_apply", .max_vgprs = if (is_rdna3) "96" else "80", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dsv41_engram_mtp.hip", "dsv41_engram_mtp", isa_audit_step, &.{
        .{ .name = "hix2_ds41_engram_dequant_f8_to_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_engram_gate_add", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_dspark_concat_taps", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_dspark_kv_commit", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_dspark_sparse_attn", .max_vgprs = "112", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_dspark_markov_bias", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_dspark_markov_bias_step", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_dspark_confidence", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_mxfp_moe_sort", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_safe_scale_f32_to_f16", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/inkling2/inkling2_prefill_attn.hip", "inkling2_prefill_attn", isa_audit_step, &.{
        .{ .name = "hix2_prefill_kv_prep_paged", .max_vgprs = "64" },
        .{ .name = "hix2_prefill_kv_state_commit", .max_vgprs = "32" },
        .{ .name = "hix2_prefill_attn_tiled_fp16", .max_vgprs = if (is_rdna3) "216" else "256", .require_insns = if (is_rdna3) &.{ WMMA_F16, DOT2_F16 } else &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_prefill_attn_tiled_i8", .max_vgprs = if (is_rdna3) "216" else "256", .require_insns = if (is_rdna3) &.{ WMMA_F16, DOT2_F16 } else &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_prefill_attn_l3_split_fp16", .max_vgprs = if (is_rdna3) "216" else "256", .require_insns = if (is_rdna3) &.{ WMMA_F16, DOT2_F16 } else &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_prefill_attn_l3_split_i8", .max_vgprs = if (is_rdna3) "216" else "256", .require_insns = if (is_rdna3) &.{ WMMA_F16, DOT2_F16 } else &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_prefill_attn_l3_combine", .max_vgprs = "48", .require_insns = &.{"global_load_dwordx4|global_load_b128"}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/inkling2/inkling2_prefill_glue.hip", "inkling2_prefill_glue", isa_audit_step, &.{
        .{ .name = "hix2_embed_norm_prefill", .max_vgprs = "32" },
        .{ .name = "hix2_attn_res_prefill", .max_vgprs = "64" },
        .{ .name = "hix2_msg_gate_prep_prefill", .max_vgprs = "32" },
        .{ .name = "hix2_msg_gate_mix_norm_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_msg_gate_mix_gv_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_msg_gate_norm_f16_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_sconv_residual_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_sconv_residual_f32_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_sconv_state_commit_f16", .max_vgprs = "32" },
        .{ .name = "hix2_sconv_state_commit_f32", .max_vgprs = "32" },
        .{ .name = "hix2_moe_accum_prefill", .max_vgprs = "48" },
        .{ .name = "hix2_moe_state_commit", .max_vgprs = "32" },
        .{ .name = "hix2_capture_tap_bf16", .max_vgprs = "16" },
        .{ .name = "hix2_final_norm_tap_prefill", .max_vgprs = "32" },
    });

    // Phase 4 Batched Multi-Sequence Decode Module
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/inkling2/inkling2_batched_decode.hip", "inkling2_batched_decode", isa_audit_step, &.{
        .{ .name = "hix2_batched_kv_prep_paged", .max_vgprs = "64" },
        .{ .name = "hix2_batched_rel_attn_split", .max_vgprs = "64", .require_insns = &.{ DOT2_F16, DOT4_I8 } },
        .{ .name = "hix2_batched_rel_attn_reduce", .max_vgprs = "32" },
        .{ .name = "hix2_batched_sconv_res", .max_vgprs = "48" },
        .{ .name = "hix2_batched_sconv_res_attn_f32", .max_vgprs = "48" },
        .{ .name = "hix2_batched_sconv_res_f32", .max_vgprs = "48" },
        .{ .name = "hix2_batched_moe_group", .max_vgprs = "48" },
        .{ .name = "hix2_batched_moe_fwht_scale", .max_vgprs = "64", .require_insns = &.{"ds_bpermute_b32|v_permlanex16_b32|ds_swizzle_b32"} },
        .{ .name = "hix2_batched_hi2_moe", .max_vgprs = "128", .require_insns = &.{ "v_perm_b32", DOT2_F16 } },
        .{ .name = "hix2_batched_moe_accum_sconv_res", .max_vgprs = "48" },
        .{ .name = "hix2_decode_l3_mq4_fp16", .max_vgprs = "96", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_decode_l3_mq4_i8", .max_vgprs = "96", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_decode_l3_mq8_fp16", .max_vgprs = "128", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_decode_l3_mq8_i8", .max_vgprs = "128", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/inkling2/inkling2_rkv_attn.hip", "inkling2_rkv_attn", isa_audit_step, &.{
        .{ .name = "hix2_inkling2_batched_kv_prep_rkv", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_kv_prep_rkv", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_batched_rel_attn_split_rkv_8b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_batched_rel_attn_split_rkv_6b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_batched_rel_attn_split_rkv_5b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_batched_rel_attn_split_rkv_4b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_batched_rel_attn_split_rkv_hi4", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{if (std.mem.startsWith(u8, gpu_arch, "gfx103")) DOT8_I4 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_rkv_8b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_rkv_6b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_rkv_5b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_rkv_4b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_rkv_hi4", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{if (std.mem.startsWith(u8, gpu_arch, "gfx103")) DOT8_I4 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_tiled_rkv_8b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_tiled_split_rkv_8b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_tiled_rkv_6b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_tiled_split_rkv_6b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_tiled_rkv_5b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_tiled_split_rkv_5b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_tiled_rkv_4b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_tiled_split_rkv_4b", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_tiled_rkv_hi4", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_inkling2_prefill_rel_attn_tiled_split_rkv_hi4", .max_vgprs = "152", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    // Phase 3B DSpark / MTP Speculative Drafter Module
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/inkling2/inkling2_dspark.hip", "inkling2_dspark", isa_audit_step, &.{
        .{ .name = "hix2_dspark_mix_rms", .max_vgprs = if (is_rdna3) "72" else "64" },
        .{ .name = "hix2_dspark_embed_block", .max_vgprs = "64" },
        .{ .name = "hix2_dspark_add_rmsnorm", .max_vgprs = "64" },
        .{ .name = "hix2_dspark_silu_mul", .max_vgprs = "48" },
        .{ .name = "hix2_dspark_linear", .max_vgprs = "96", .require_insns = &.{ DOT2_F16, "global_load_.*slc" } },
        .{ .name = "hix2_dspark_qkv_prep", .max_vgprs = "64" },
        .{ .name = "hix2_dspark_attn_split", .max_vgprs = "128", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_dspark_attn_combine", .max_vgprs = "48" },
        .{ .name = "hix2_dspark_markov_step", .max_vgprs = "64" },
        .{ .name = "hix2_dspark_head_logits", .max_vgprs = "64", .require_insns = &.{DOT2_F16} },
        .{ .name = "hix2_dspark_argmax", .max_vgprs = "32" },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/inkling2/inkling2_vit.hip", "inkling2_vit", isa_audit_step, &.{
        .{ .name = "hix2_vit_gather_patches", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_gemm", .max_vgprs = "256", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_embed", .max_vgprs = "128", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_layernorm", .max_vgprs = "128", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_rope_tables", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_rope_qk", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_pool", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_attention", .max_vgprs = "128", .require_insns = &.{if (is_rdna3) WMMA_F16 else DOT2_F16}, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_inject_embeds", .max_vgprs = "32", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_rgb_to_cells", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_vit_nv12_to_cells", .max_vgprs = "48", .forbid_insns = &.{"flat_load_"} },
    });

    // Phase 4 Push-Only P2P Collective Module
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/p2p_allreduce.hip", "p2p_allreduce", isa_audit_step, &.{
        .{ .name = "hix2_p2p_tp4_oneshot_mhc_f16", .max_vgprs = "80", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{ "flat_load_", "v_fma_mixlo_f16", "v_fma_mixhi_f16" } },
        .{ .name = "hix2_p2p_allreduce_f16", .max_vgprs = "80", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allreduce_ti8_f16", .max_vgprs = "80", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_ti8_rs_f16", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_ti8_ag_f16", .max_vgprs = if (is_rdna3) "88" else "80", .require_insns = &.{ "s_waitcnt_vscnt", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_ti8_unp_f16", .max_vgprs = "64", .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allreduce_f32", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allreduce_pipe_f16", .max_vgprs = "80", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allreduce_pipe_f32", .max_vgprs = "80", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allreduce_pipe_bf16", .max_vgprs = "80", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allreduce_coded_u4_f16", .max_vgprs = "80", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allreduce_coded_u4_bf16", .max_vgprs = "80", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allreduce_wht6_f16", .max_vgprs = "80", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allreduce_wht6_bf16", .max_vgprs = "80", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_allgather_f16", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_hier_4x2_allgather_rows_i8_f16", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_hier_4x2_allgather_rows_f16", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_island_host_gather_u32", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep", "global_store_dwordx4|global_store_b128" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_argmax_f32", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_hier_4x2_allreduce_f16", .max_vgprs = "96", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_hier_4x2_allreduce_mhc_combine_f16", .max_vgprs = "96", .require_insns = &.{ "s_waitcnt_vscnt", "s_sleep" }, .forbid_insns = &.{"flat_load_"} },
        .{ .name = "hix2_p2p_zero_u32", .max_vgprs = "16", .forbid_insns = &.{"flat_load_"} },
    });

    // Pipeline Parallel (PP=N) Wave32 P2P Stage Handoff Module
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/p2p_pp_handoff.hip", "p2p_pp_handoff", isa_audit_step, &.{
        .{ .name = "hix2_pp_push_act", .max_vgprs = "64", .require_insns = &.{ "s_waitcnt_vscnt", "buffer_store_dwordx4|buffer_store_b128" }, .forbid_insns = &.{"flat_load_|flat_store_|v_movrel"} },
        .{ .name = "hix2_pp_wait_recv", .max_vgprs = "64", .require_insns = &.{"s_sleep"}, .forbid_insns = &.{"flat_load_|flat_store_|v_movrel"} },
        .{ .name = "hix2_pp_token_writeback", .max_vgprs = "32", .require_insns = &.{ "s_waitcnt_vscnt", "buffer_store_dword|buffer_store_b32" }, .forbid_insns = &.{"flat_load_|flat_store_|v_movrel"} },
    });

    // DeepSeek-V4.1 RDNA kernels
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dsv41_mhc.hip", "dsv41_mhc", isa_audit_step, &.{
        .{ .name = "hix2_ds41_embed_gather", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_rmsnorm", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_rmsnorm_ordered", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_mhc_gates", .max_vgprs = if (is_rdna3) "88" else "72", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_mhc_gates_p1", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_mhc_gates_p1_m4", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_mhc_gates_p1_m8", .max_vgprs = "128", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_mhc_gates_p1_gemm", .max_vgprs = "80", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_mhc_gates_p1_pre_mix", .max_vgprs = "72", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_mhc_gates_p2", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_mhc_pre_mix", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_mhc_combine", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_mhc_collapse", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dsv41_sparse_mla.hip", "dsv41_sparse_mla", isa_audit_step, &.{
        .{ .name = "hix2_ds41_rope_partial", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_kv_window_store", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_compress_pool", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_indexer_score", .max_vgprs = "48", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_indexer_score_b8", .max_vgprs = "48", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_indexer_score_bm32", .max_vgprs = if (std.mem.eql(u8, gpu_arch, "gfx1011")) "72" else "48", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_indexer_topk", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_indexer_topk_radix", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_indexer_quant_i8", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_indexer_score_i8_bm64", .max_vgprs = if (is_rdna3) "112" else "96", .max_sgprs = "96", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_indexer_score_i8_narrow", .max_vgprs = if (is_rdna3) "112" else "96", .max_sgprs = "96", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_indexer_score_i8_bm32_bn64_h4", .max_vgprs = if (is_rdna3) "112" else "96", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_indexer_score_i8_compact", .max_vgprs = "64", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_kv_quant_i8_g32", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_mqa8", .max_vgprs = "64", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_mqa8_splitk", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_mqa8_splitk_i8", .max_vgprs = if (is_rdna3) "96" else "64", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_mqa8_splitk_ring", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_mqa8_splitk_i8_ring", .max_vgprs = if (is_rdna3) "96" else "64", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_splitk_reduce", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_copy_rows", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_strided_copy_2d", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_materialize_selected_kv_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_materialize_selected_kv_i8", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_mqa8_splitk_premat", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_mqa8_splitk_i8_premat", .max_vgprs = if (is_rdna3) "96" else "64", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_idx_topk_merge_pairs", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dsv41_mla_kvstream.hip", "dsv41_mla_kvstream", isa_audit_step, &.{
        .{ .name = "hix2_ds41_mla_kv_resolve_meta", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_mla_kv_copy_misses", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dsv41_rkv_mla.hip", "dsv41_rkv_mla", isa_audit_step, &.{
        .{ .name = "hix2_ds41_kv_quant_rkv", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_kv_quant_rkv_8b", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_rkv_8b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_rkv_8b_gen", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_rkv_8b_pf_sdot4", .max_vgprs = if (is_rdna3) "96" else "64", .require_insns = &.{ DOT4_I8, DOT2_F16 }, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_rkv_6b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_rkv_5b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_rkv_4b", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_rkv_hi4", .max_vgprs = if (is_rdna3) "96" else "80", .require_insns = &.{if (std.mem.startsWith(u8, gpu_arch, "gfx103")) DOT8_I4 else DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_kv_quant_fp8_e4m3", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_kv_quant_fp8_e5m2", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_rkv_fp8_e4m3", .max_vgprs = "64", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sparse_mla_rkv_fp8_e5m2", .max_vgprs = "64", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dsv41_spotlight_mla.hip", "dsv41_spotlight_mla", isa_audit_step, &.{
        .{ .name = "hix2_ds41_spotlight_mla_lse_f16", .max_vgprs = "80", .max_sgprs = "96", .require_insns = &.{ DOT2_F16, "v_permlanex16_b32" }, .forbid_insns = &.{ "flat_load_|flat_store_", "flat_atomic_" } },
        .{ .name = "hix2_ds41_spotlight_mla_accum_f16", .max_vgprs = "80", .max_sgprs = "96", .require_insns = &.{ DOT2_F16, "v_permlanex16_b32" }, .forbid_insns = &.{ "flat_load_|flat_store_", "flat_atomic_" } },
    });

    const vgpr_file = kir_targets.vgprFileSpec(gpu_arch);
    const mega_max_vgprs: []const u8 = if (vgpr_file.vgprs_per_simd >= 1536) "144" else "128";
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dsv41_megakernel.hip", "dsv41_megakernel", isa_audit_step, &.{
        .{ .name = "hix2_dsv41_decode_megakernel_v6", .max_vgprs = mega_max_vgprs, .max_sgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dsv41_decode_megakernel_v6_tp", .max_vgprs = mega_max_vgprs, .max_sgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dsv41_decode_slice_v6_tp", .max_vgprs = mega_max_vgprs, .max_sgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dsv41_verify_megakernel_v6_tp_m6", .max_vgprs = mega_max_vgprs, .max_sgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dsv41_verify_megakernel_v6_tp_m8", .max_vgprs = mega_max_vgprs, .max_sgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dsv41_verify_slice_v6_tp_m6", .max_vgprs = mega_max_vgprs, .max_sgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_dsv41_verify_slice_v6_tp_m8", .max_vgprs = mega_max_vgprs, .max_sgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dsv41_fitq2_verify_tile.hip", "dsv41_fitq2_verify_tile", isa_audit_step, &.{
        .{ .name = "hix2_ds41_verify_v2_plain8", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_reuse8_fq4", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_reuse8_fq5", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_reuse8_fq5p5", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_reuse8_fq6", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_reuse8_v2_plain8", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_verify_bytes_fq4", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_verify_bytes_fq5", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_verify_bytes_fq5p5", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_verify_bytes_fq6", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_expand_tile_fq4", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_expand_tile_fq5", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_expand_tile_fq5p5", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_expand_tile_fq6", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_verify_fq4", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_verify_groups_lo", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sk4_fq4", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sk4_fq5", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sk4_fq5p5", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sk4_fq6", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_sk4_groups_lo", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_verify_fq5", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_verify_fq5p5", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_verify_fq6", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dsv41_fitq2_decode_stage.hip", "dsv41_fitq2_decode_stage", isa_audit_step, &.{
        .{ .name = "hix2_ds41_fitq2_decode_stage_prepare", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_decode_stage_copy", .max_vgprs = "40", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_decode_loan_prepare", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_decode_adaptive_loan_prepare", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_decode_frequency_prepare", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_prepare24", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_group24", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_decode_loan_copy", .max_vgprs = "40", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_decode_loan_copy_down", .max_vgprs = "40", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_partition", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_decode_loan_copy_gate", .max_vgprs = "40", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_decode_loan_copy_pipelined", .max_vgprs = "40", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_kv_loan_prepare", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_kv_loan_prepare24", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_kv_loan_copy", .max_vgprs = "40", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_kv_loan_copy_gate", .max_vgprs = "40", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fitq2_kv_loan_copy_down", .max_vgprs = "40", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_zero", .max_vgprs = "24", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dsv41_moe.hip", "dsv41_moe", isa_audit_step, &.{
        .{ .name = "hix2_ds41_router", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_router_p1", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_router_p2", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_router_gemm_bf16", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_router_gemm_i8", .max_vgprs = "96", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_router_quant_x_i8", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_clamped_swiglu", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_moe_accum", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_moe_accum_vec8", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_moe_accum_vec8_p2p_stage", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_dense_bf16_gemv", .max_vgprs = "48", .require_insns = &.{"global_load_.*slc"}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_dense_bf16_gemm", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_argmax_f32", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_argmax_pair_f32", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_moe_bucket", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_ep_filter_routes", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_rmsnorm_fwht_i8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_rmsnorm_fwht_router_i8", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_clamped_swiglu_fwht_i8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_clamped_swiglu_fwht_i8_w32", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_clamped_swiglu_fwht_i8_cta", .max_vgprs = "96", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_fwht_quant_i8_strided", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    // Opt-in W4A4 prefill GEMM (HIX2_W4A4_PREFILL=1, default OFF):
    // gfx103x uses v_dot8_i32_i4; gfx11xx uses v_wmma_i32_16x16x16_iu4; gfx101x falls back to sdot4.
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/w4a4_prefill.hip", "w4a4_prefill", isa_audit_step, &.{
        .{ .name = "hix2_w4a4_pack_act_i8_to_i4", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_w4a4_pack_w_i8_to_i4", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_w4a4_pack_w_mxfp4_to_i4", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{
            .name = "hix2_w4a4_gemm_64x128",
            .max_vgprs = if (vgpr_file.vgprs_per_simd >= 1536) "144" else "128",
            .require_insns = &.{if (std.mem.startsWith(u8, gpu_arch, "gfx103")) DOT8_I4 else if (is_rdna3) "v_wmma_i32_16x16x16_iu4" else DOT4_I8},
            .forbid_insns = &.{"flat_load_|flat_store_"},
        },
    });
    // Canonical unified HI4 2-kernel fused RDNA3/RDNA2/RDNA1 runtime pipeline.
    const hi4_max_vgprs = if (vgpr_file.vgprs_per_simd >= 1536) "144" else "128";
    // PAD20 (43 KB LDS) caps gfx1100 g128 at 2 WGs/WGP (8 w/simd, 192 VGPR ceiling); 160 holds 156 VGPRs with 0 spills.
    const hi4_g128_max_vgprs = if (vgpr_file.vgprs_per_simd >= 1536) "160" else "128";
    const hi4_req_insn = if (std.mem.startsWith(u8, gpu_arch, "gfx103")) DOT8_I4 else if (is_rdna3) "v_wmma_i32_16x16x16_iu4" else DOT4_I8;
    const hi4_gemv_req_insn = if (std.mem.startsWith(u8, gpu_arch, "gfx103")) DOT8_I4 else DOT4_I8;
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/quant/hi4_fused.hip", "hi4_fused", isa_audit_step, &.{
        .{ .name = "hix2_hi4_fused_act_prep", .max_vgprs = "64", .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"} },
        .{ .name = "hix2_hi4_gemv_g32_fused_epilogue", .max_vgprs = "80", .require_insns = &.{hi4_gemv_req_insn}, .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"} },
        .{ .name = "hix2_hi4_gemv_g32_asym_fused_epilogue", .max_vgprs = "80", .require_insns = &.{hi4_gemv_req_insn}, .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"} },
        .{ .name = "hix2_hi4_gemv_g128_fused_epilogue", .max_vgprs = "80", .require_insns = &.{hi4_gemv_req_insn}, .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"} },
        .{ .name = "hix2_hi4_gemv_g128_asym_fused_epilogue", .max_vgprs = "80", .require_insns = &.{hi4_gemv_req_insn}, .forbid_insns = &.{"ds_write|ds_read|flat_load_|flat_store_"} },
        .{ .name = "hix2_hi4_gemm_g32_fused_epilogue", .max_vgprs = hi4_max_vgprs, .require_insns = &.{hi4_req_insn}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hi4_gemm_g32_asym_fused_epilogue", .max_vgprs = hi4_max_vgprs, .require_insns = &.{hi4_req_insn}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hi4_gemm_g128_fused_epilogue", .max_vgprs = hi4_g128_max_vgprs, .require_insns = &.{hi4_req_insn}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hi4_gemm_g128_asym_fused_epilogue", .max_vgprs = hi4_max_vgprs, .require_insns = &.{hi4_req_insn}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_hi4_gemm_g128_128x128_fused_epilogue", .max_vgprs = hi4_g128_max_vgprs, .require_insns = &.{hi4_req_insn}, .forbid_insns = &.{"flat_load_|flat_store_"} },
    });
    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/deepseek41/dsv41_trellismx.hip", "dsv41_trellismx", isa_audit_step, &.{
        .{ .name = "hix2_ds41_trellismx_input_boundary_i8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_trellismx_inter_boundary_i8", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_trellismx_output_accum", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_trellismx_decode_i8_csf", .max_vgprs = if (is_rdna3) "96" else "80", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_trellismx_gemv_grouped", .max_vgprs = if (is_rdna3) "128" else "112", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_trellismx_gemv_grouped_i8", .max_vgprs = "96", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_trellismx_gemv_grouped_k4", .max_vgprs = "96", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_trellismx_moe_gemm", .max_vgprs = if (is_rdna3) "128" else "112", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_trellismx_moe_gemm_i8", .max_vgprs = "112", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_trellismx_moe_gemm_k4", .max_vgprs = if (is_rdna3) "112" else "96", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_quant_i8_row", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_i8_blk64_gemv", .max_vgprs = "64", .require_insns = &.{DOT4_I8}, .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_rmsnorm_quant_i8_row", .max_vgprs = "64", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_ds41_clamped_swiglu_quant_i8_row", .max_vgprs = "48", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/lean_attn_emit.hip", "lean_attn_emit", isa_audit_step, &.{
        .{ .name = "hix2_lean_attn_gqa128_fp16", .max_vgprs = "64", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{ "flat_load_|flat_store_", "flat_atomic_" } },
        .{ .name = "hix2_lean_attn_gqa128_i8", .max_vgprs = "64", .forbid_insns = &.{ "flat_load_|flat_store_", "flat_atomic_" } },
        .{ .name = "hix2_lean_attn_gqa256_fp16", .max_vgprs = "64", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{ "flat_load_|flat_store_", "flat_atomic_" } },
        .{ .name = "hix2_lean_attn_gqa256_i8", .max_vgprs = "80", .forbid_insns = &.{ "flat_load_|flat_store_", "flat_atomic_" } },
        .{ .name = "hix2_lean_attn_mla576_fp16", .max_vgprs = "96", .require_insns = &.{DOT2_F16}, .forbid_insns = &.{ "flat_load_|flat_store_", "flat_atomic_" } },
        .{ .name = "hix2_lean_attn_mla576_i8", .max_vgprs = "96", .forbid_insns = &.{ "flat_load_|flat_store_", "flat_atomic_" } },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/grammar_mask_emit.hip", "grammar_mask_emit", isa_audit_step, &.{
        .{ .name = "hix2_grammar_mask_f32", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
        .{ .name = "hix2_grammar_mask_f16", .max_vgprs = "32", .forbid_insns = &.{"flat_load_|flat_store_"} },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/kv_o1_emit.hip", "kv_o1_kir", isa_audit_step, &.{
        .{ .name = "hix2_kvo1_salience_score_f32", .max_vgprs = "80", .max_sgprs = "88", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_kvo1_fw_delta_update_f16", .max_vgprs = "80", .max_sgprs = "88", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_kvo1_fw_delta_update_kv_block", .max_vgprs = "96", .max_sgprs = "96", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_kvo1_fw_query_fuse_f16", .max_vgprs = "80", .max_sgprs = "88", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_kvo1_landmark_update_kv_block", .max_vgprs = "64", .max_sgprs = "88", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_kvo1_landmark_score_i8", .max_vgprs = "48", .max_sgprs = "64", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_kvo1_landmark_topk_select", .max_vgprs = "64", .max_sgprs = "64", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
        .{ .name = "hix2_kvo1_landmark_merge_attn_f16", .max_vgprs = "64", .max_sgprs = "64", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
    });

    _ = buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/rkv_emit.hip", "rkv_kir", isa_audit_step, &.{
        .{ .name = "hix2_rkv_encode_roundtrip_f32", .max_vgprs = "48", .max_sgprs = "64", .forbid_insns = &.{ "flat_load_|flat_store_", "v_movrel" } },
    });

    // Bootstrap small-BAR GPU blit copy module (embedded in hix2 binary)
    return buildHipHsacoModule(b, kir_exe, llvm_bin, rocm_path, gpu_arch, multi_arch, filter, built_hsacos, "kernels/hip/common/blit_copy.hip", "blit_copy", isa_audit_step, &.{
        .{ .name = "hix2_blit_copy", .max_vgprs = "32" },
        .{ .name = "hix2_blit_batch", .max_vgprs = "32" },
    });
}

fn buildMetalModule(
    b: *std.Build,
    src_path: []const u8,
    stem: []const u8,
    metal_step: *std.Build.Step,
) void {
    const air_cmd = b.addSystemCommand(&.{
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        "-std=metal4.0",
        "-O2",
        "-I",
        "abi",
        "-I",
        "kernels/metal/common",
        "-c",
    });
    air_cmd.addFileArg(b.path(src_path));
    const dep_headers = [_][]const u8{
        "abi/hix2_abi.h",
        "abi/common/hix2_common_abi.h",
        "abi/common/hix2_pp_abi.h",
        "abi/common/hix2_quant_abi.h",
        "abi/common/hix2_exlr8_abi.h",
        "abi/common/hix2_hi2_v7_abi.h",
        "abi/common/hix2_kv_o1_abi.h",
        "abi/common/hix2_spec_abi.h",
        "abi/common/hix2_solospec_abi.h",
        "abi/lfm3/hix2_lfm3_abi.h",
        "abi/deepseek41/hix2_deepseek41_abi.h",
        "kernels/metal/common/hix2_metal_block_union.h",
        "kernels/metal/common/hix2_metal_common.h",
        "kernels/metal/common/hix2_metal_epilogue.h",
        "kernels/metal/common/hix2_metal_fitq2_dot.h",
        "kernels/metal/common/hix2_metal_fwht.h",
        "kernels/metal/common/hix2_metal_moe_sort.h",
        "kernels/metal/common/hix2_metal_nax.h",
        "kernels/metal/common/hix2_metal_reduce.h",
        "kernels/metal/common/hix2_metal_rkv.h",
        "kernels/metal/common/hix2_metal_rkv_gqa.h",
        "kernels/metal/common/hix2_metal_tiles.h",
        "kernels/metal/common/hix2_metal_u24_k0.h",
        "kernels/metal/inkling2/hix2_inkling2_metal.h",
        "kernels/metal/quant/hix2_metal_hi2_v6.h",
        "kernels/metal/qwen4/qwen4_hi2v7_moe_abi_metal.h",
    };
    for (dep_headers) |hdr| {
        air_cmd.addFileInput(b.path(hdr));
    }
    air_cmd.addArg("-o");
    const air_file = air_cmd.addOutputFileArg(b.fmt("{s}.air", .{stem}));

    const lib_cmd = b.addSystemCommand(&.{
        "xcrun",
        "-sdk",
        "macosx",
        "metallib",
    });
    lib_cmd.addFileArg(air_file);
    lib_cmd.addArg("-o");
    const lib_file = lib_cmd.addOutputFileArg(b.fmt("{s}.metallib", .{stem}));

    const inst = b.addInstallFileWithDir(lib_file, .{ .custom = "metallib" }, b.fmt("{s}.metallib", .{stem}));
    metal_step.dependOn(&inst.step);
    b.getInstallStep().dependOn(&inst.step);
}

fn buildAllMetalModules(b: *std.Build, metal_step: *std.Build.Step, filter: *HipBuildFilter) void {
    const specs = [_]struct { src: []const u8, stem: []const u8 }{
        .{ .src = "kernels/metal/common/doorbell_ping.metal", .stem = "doorbell_ping" },
        .{ .src = "kernels/metal/common/vision_media.metal", .stem = "vision_media" },
        .{ .src = "kernels/metal/common/blit_copy.metal", .stem = "blit_copy" },
        .{ .src = "kernels/metal/common/common_ops.metal", .stem = "common_ops" },
        .{ .src = "kernels/metal/common/glp_common.metal", .stem = "glp_common" },
        .{ .src = "kernels/metal/common/kir_spec_metal.metal", .stem = "kir_spec_ops" },
        .{ .src = "kernels/metal/common/solospec_metal.metal", .stem = "solospec_ops" },
        .{ .src = "kernels/metal/common/dense_gemm.metal", .stem = "dense_gemm" },
        .{ .src = "kernels/metal/common/lean_attn_metal.metal", .stem = "lean_attn_metal" },
        .{ .src = "kernels/metal/common/grammar_mask_metal.metal", .stem = "grammar_mask_metal" },
        .{ .src = "kernels/metal/common/kv_o1_metal.metal", .stem = "kv_o1_metal" },
        .{ .src = "kernels/metal/lfm3/lfm3_block.metal", .stem = "lfm3_block" },
        .{ .src = "kernels/metal/lfm3/lfm3_vision.metal", .stem = "lfm3_vision" },
        .{ .src = "kernels/metal/lfm3/lfm3_audio.metal", .stem = "lfm3_audio" },
        .{ .src = "kernels/metal/glimmer/glimmer_ops.metal", .stem = "glimmer_ops" },
        .{ .src = "kernels/metal/inkling2/inkling2_moe_ops.metal", .stem = "inkling2_moe_ops" },
        .{ .src = "kernels/metal/inkling2/inkling2_prefill_glue.metal", .stem = "inkling2_prefill_glue" },
        .{ .src = "kernels/metal/inkling2/inkling2_prefill_attn.metal", .stem = "inkling2_prefill_attn" },
        .{ .src = "kernels/metal/inkling2/inkling2_batched_decode.metal", .stem = "inkling2_batched_decode" },
        .{ .src = "kernels/metal/inkling2/inkling2_rkv_attn.metal", .stem = "inkling2_rkv_attn" },
        .{ .src = "kernels/metal/qwen4/qwen4_ops.metal", .stem = "qwen4_ops" },
        .{ .src = "kernels/metal/qwen4/dflash2.metal", .stem = "dflash2" },
        .{ .src = "kernels/metal/quant/hi2_v6_metal.metal", .stem = "hi2_v6" },
        .{ .src = "kernels/metal/quant/fitq2_metal.metal", .stem = "fitq2_metal" },
        .{ .src = "kernels/metal/quant/hi2_v7.metal", .stem = "hi2_v7" },
        .{ .src = "kernels/metal/quant/mxfp_metal.metal", .stem = "mxfp_gemm" },
        .{ .src = "kernels/metal/quant/exlr8_metal.metal", .stem = "exlr8_metal" },
        .{ .src = "kernels/metal/deepseek41/dsv41_mhc.metal", .stem = "dsv41_mhc" },
        .{ .src = "kernels/metal/deepseek41/dsv41_sparse_mla.metal", .stem = "dsv41_sparse_mla" },
        .{ .src = "kernels/metal/deepseek41/dsv41_moe.metal", .stem = "dsv41_moe" },
        .{ .src = "kernels/metal/deepseek41/dsv41_engram_mtp.metal", .stem = "dsv41_engram_mtp" },
        .{ .src = "kernels/metal/deepseek41/dsv41_trellismx_metal.metal", .stem = "dsv41_trellismx" },
        .{ .src = "kernels/metal/deepseek41/dspine_body.metal", .stem = "dspine_body" },
        .{ .src = "kernels/metal/deepseek41/dspine_head.metal", .stem = "dspine_head" },
        .{ .src = "kernels/metal/deepseek41/dspine_tail.metal", .stem = "dspine_tail" },
    };
    for (specs) |s| {
        if (!filter.matches(s.src, s.stem)) continue;
        buildMetalModule(b, s.src, s.stem, metal_step);
    }
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const is_linux_target = target.result.os.tag == .linux;
    const is_macos_target = target.result.os.tag == .macos;
    const is_windows_target = target.result.os.tag == .windows;
    const build_hip = b.option(bool, "build-hip", "Compile AMD HIP .hsaco kernel modules (default: true on Linux)") orelse is_linux_target;
    const build_ebpf = b.option(bool, "build-ebpf", "Compile Linux eBPF KFD watchdog object (default: true on Linux)") orelse is_linux_target;
    const build_metal = b.option(bool, "build-metal", "Compile Apple Metal .metallib modules and ObjC bridge (default: true on macOS)") orelse is_macos_target;

    const rocm_path = b.option([]const u8, "rocm-path", "Path to ROCm root for HIP headers") orelse resolveDefaultRocmPath(b);
    const llvm_bin = b.option([]const u8, "llvm-bin", "Path to ROCm LLVM bin dir") orelse resolveDefaultLlvmBin(b, rocm_path);
    const bpf_clang = b.option([]const u8, "bpf-clang", "Host clang binary for eBPF compilation") orelse "/usr/bin/clang";
    const raw_arch = b.option([]const u8, "gpu-arch", "Target AMD GPU arch (auto, both, or comma-separated gfx1011..gfx1012, gfx1030..gfx1036, gfx1100..gfx1103; default: auto)") orelse "auto";
    const module_opt = b.option([]const u8, "module", "Build/audit only a single HIP/Metal module stem (e.g. dsv41_sparse_mla)");
    const only_models_opt = b.option([]const u8, "only-models", "Build only common + quant + listed model dirs (comma-separated, e.g. deepseek41)");
    const embed_hsaco = b.option(bool, "embed-hsaco", "Embed compressed multi-arch hsaco/{arch}/ bundle into bin/hix2 (default: false)") orelse false;
    const gpu_arches = resolveTargetArches(b, raw_arch);
    const multi_arch = gpu_arches.len > 1;

    const hsaco_step = b.step("hsaco", "Compile and install AMD HIP .hsaco kernel modules (with ISA audits)");
    var hip_filter = HipBuildFilter{
        .module_stem = if (module_opt) |m| blk: {
            const trimmed = std.mem.trim(u8, m, " \t");
            if (trimmed.len == 0) std.debug.panic("Empty -Dmodule value", .{});
            break :blk trimmed;
        } else null,
        .only_models = if (only_models_opt) |om| parseOnlyModels(b, om) else null,
        .hsaco_step = hsaco_step,
    };

    const options = b.addOptions();
    options.addOption([]const u8, "gpu_arch", gpu_arches[0]);
    options.addOption([]const []const u8, "gpu_arches", gpu_arches);
    options.addOption(bool, "build_metal", build_metal);
    options.addOption(bool, "embed_hsaco", embed_hsaco);
    options.addOption(bool, "enable_deepseek41", modelEnabled(hip_filter.only_models, "deepseek41"));
    options.addOption(bool, "enable_glimmer", modelEnabled(hip_filter.only_models, "glimmer"));
    options.addOption(bool, "enable_hy41", modelEnabled(hip_filter.only_models, "hy41"));
    options.addOption(bool, "enable_inkling2", modelEnabled(hip_filter.only_models, "inkling2"));
    options.addOption(bool, "enable_lfm3", modelEnabled(hip_filter.only_models, "lfm3"));
    options.addOption(bool, "enable_mistral5", modelEnabled(hip_filter.only_models, "mistral5"));
    options.addOption(bool, "enable_qwen4", modelEnabled(hip_filter.only_models, "qwen4"));
    const build_options_mod = options.createModule();

    const kir_exe = buildHostKirTool(b);
    const verify_graph_step = b.step("verify-graph", "Verify HIX2-KIR structural zero-eager decode and VCN vision graph contracts");
    const kir_verify_graph = b.addRunArtifact(kir_exe);
    kir_verify_graph.addArgs(&.{ "verify-graph", "--root", "." });
    verify_graph_step.dependOn(&kir_verify_graph.step);

    const isa_audit_step = b.step("isa-audit", "Run ISA/VGPR/scratch audit gates on compiled .hsaco objects");
    const kir_emit_check = b.addRunArtifact(kir_exe);
    kir_emit_check.addArgs(&.{ "emit", "--check" });
    isa_audit_step.dependOn(&kir_emit_check.step);
    isa_audit_step.dependOn(&kir_verify_graph.step);

    var built_hsacos: std.ArrayList(BuiltHsacoEntry) = .empty;
    var blit_rdna1: ?std.Build.LazyPath = null;
    var blit_rdna2: ?std.Build.LazyPath = null;
    var blit_rdna3: ?std.Build.LazyPath = null;
    if (build_hip) {
        for (gpu_arches) |arch| {
            const blit = buildAllHipModulesForArch(b, kir_exe, llvm_bin, rocm_path, arch, multi_arch, &hip_filter, if (embed_hsaco) &built_hsacos else null, isa_audit_step);
            if (std.mem.startsWith(u8, arch, "gfx11")) {
                blit_rdna3 = blit;
            } else if (std.mem.startsWith(u8, arch, "gfx101")) {
                blit_rdna1 = blit;
            } else {
                blit_rdna2 = blit;
            }
        }
    }

    // Phase 4 Non-BTF eBPF Watchdog Object (ebpf/kfd_watch.bpf.c -> zig-out/ebpf/kfd_watch.bpf.o)
    const ebpf_step = b.step("ebpf", "Compile non-BTF eBPF KFD eviction/reclaim watchdog (.bpf.o)");
    if (build_ebpf) {
        const bpf_cc = b.addSystemCommand(&.{
            bpf_clang,
            "-O2",
            "-g",
            "-target",
            "bpf",
            "-D__TARGET_ARCH_x86",
            "-idirafter",
            "/usr/include/x86_64-linux-gnu",
            "-c",
        });
        bpf_cc.addFileArg(b.path("ebpf/kfd_watch.bpf.c"));
        bpf_cc.addArg("-o");
        const bpf_obj = bpf_cc.addOutputFileArg("kfd_watch.bpf.o");
        const install_bpf = b.addInstallFileWithDir(bpf_obj, .{ .custom = "ebpf" }, "kfd_watch.bpf.o");
        ebpf_step.dependOn(&install_bpf.step);
        b.getInstallStep().dependOn(&install_bpf.step);
    }

    const metal_step = b.step("metal", "Compile Apple Silicon Metal .metallib kernel modules");
    if (build_metal) {
        buildAllMetalModules(b, metal_step, &hip_filter);
    }

    if (hip_filter.module_stem) |want| {
        if ((build_hip or build_metal) and !hip_filter.matched_module) {
            std.debug.panic("Unknown -Dmodule={s} (no matching HIP/Metal module stem)", .{want});
        }
    }
    if (hip_filter.only_models) |models| {
        if ((build_hip or build_metal) and hip_filter.module_stem == null) {
            for (models) |m| {
                const gi = hipGroupIndex(m) orelse continue;
                if (!hip_filter.matched_groups[gi]) {
                    std.debug.panic("No matching HIP/Metal module for '{s}' in -Donly-models (with current enabled backends)", .{m});
                }
            }
        }
    }
    if (embed_hsaco and !build_hip) {
        std.debug.panic("-Dembed-hsaco=true requires -Dbuild-hip=true", .{});
    }

    // -----------------------------------------------------------------------
    // 3. Shared C ABI module & Zig host executable (zero ROCm libs linked)
    // -----------------------------------------------------------------------
    const translate_abi = b.addTranslateC(.{
        .root_source_file = b.path("abi/hix2_abi.h"),
        .target = target,
        .optimize = optimize,
    });
    const abi_mod = translate_abi.createModule();

    const util_mod = b.createModule(.{
        .root_source_file = b.path("src/util/util.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const codebooks_mod = b.createModule(.{
        .root_source_file = b.path("src/cpu/codebooks.zig"),
        .target = target,
        .optimize = optimize,
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "abi", .module = abi_mod },
            .{ .name = "build_options", .module = build_options_mod },
            .{ .name = "codebooks", .module = codebooks_mod },
            .{ .name = "util", .module = util_mod },
        },
    });

    const empty_blit_wf = b.addWriteFiles();
    const empty_blit = empty_blit_wf.add("empty_blit.hsaco", "");

    const embedded_bundle_file: std.Build.LazyPath = if (embed_hsaco) blk_pack: {
        const hsaco_bundle_mod = b.createModule(.{
            .root_source_file = b.path("src/hal/hsaco_bundle.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseFast,
        });
        const packer_exe = b.addExecutable(.{
            .name = "pack_hsaco_bundle",
            .root_module = b.createModule(.{
                .root_source_file = b.path("tools/pack_hsaco_bundle.zig"),
                .target = b.graph.host,
                .optimize = .ReleaseFast,
                .imports = &.{
                    .{ .name = "hsaco_bundle", .module = hsaco_bundle_mod },
                },
            }),
        });
        packer_exe.use_llvm = true;
        const pack_cmd = b.addRunArtifact(packer_exe);
        pack_cmd.addArg("--codec");
        pack_cmd.addArg("zlib");
        pack_cmd.addArg("--out");
        const out_bundle = pack_cmd.addOutputFileArg("embedded_hsaco.h2hb");
        for (built_hsacos.items) |entry| {
            pack_cmd.addArgs(&.{ "--entry-meta", b.fmt("{s}:{s}", .{ entry.arch, entry.name }) });
            pack_cmd.addPrefixedFileArg("--entry-file=", entry.file);
        }
        break :blk_pack out_bundle;
    } else empty_blit;

    exe_mod.addAnonymousImport("blit_copy_rdna1_hsaco", .{ .root_source_file = blit_rdna1 orelse empty_blit });
    exe_mod.addAnonymousImport("blit_copy_rdna2_hsaco", .{ .root_source_file = blit_rdna2 orelse empty_blit });
    exe_mod.addAnonymousImport("blit_copy_rdna3_hsaco", .{ .root_source_file = blit_rdna3 orelse empty_blit });
    exe_mod.addAnonymousImport("embedded_hsaco_bundle", .{ .root_source_file = embedded_bundle_file });

    const exe = b.addExecutable(.{
        .name = "hix2-smoke",
        .root_module = exe_mod,
    });
    exe.use_llvm = true;

    // -----------------------------------------------------------------------
    // 4. Host unit tests (zig build test) & x86_64 AVX2 / AVX-512 SIMD objects
    // -----------------------------------------------------------------------
    const test_step = b.step("test", "Run host unit tests");
    const main_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "build_options", .module = build_options_mod },
                .{ .name = "codebooks", .module = codebooks_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    main_tests.use_llvm = true;
    main_tests.root_module.addAnonymousImport("blit_copy_rdna1_hsaco", .{ .root_source_file = empty_blit });
    main_tests.root_module.addAnonymousImport("blit_copy_rdna2_hsaco", .{ .root_source_file = empty_blit });
    main_tests.root_module.addAnonymousImport("blit_copy_rdna3_hsaco", .{ .root_source_file = empty_blit });
    main_tests.root_module.addAnonymousImport("embedded_hsaco_bundle", .{ .root_source_file = empty_blit });

    if (build_metal) {
        const objc_flags = [_][]const u8{ "-fobjc-arc", "-O2", "-Wall", "-Wextra" };
        exe_mod.addIncludePath(b.path("src"));
        exe_mod.addCSourceFiles(.{ .files = &.{ "src/hal/metal_bridge.m", "src/hal/metal_media.m" }, .flags = &objc_flags });
        exe_mod.linkFramework("Foundation", .{});
        exe_mod.linkFramework("Metal", .{});
        exe_mod.linkFramework("IOKit", .{});
        exe_mod.linkFramework("VideoToolbox", .{});
        exe_mod.linkFramework("CoreMedia", .{});
        exe_mod.linkFramework("CoreVideo", .{});
        exe_mod.linkFramework("ImageIO", .{});
        exe_mod.linkFramework("CoreGraphics", .{});
        exe_mod.linkFramework("IOSurface", .{});

        main_tests.root_module.addIncludePath(b.path("src"));
        main_tests.root_module.addCSourceFiles(.{ .files = &.{ "src/hal/metal_bridge.m", "src/hal/metal_media.m" }, .flags = &objc_flags });
        main_tests.root_module.linkFramework("Foundation", .{});
        main_tests.root_module.linkFramework("Metal", .{});
        main_tests.root_module.linkFramework("IOKit", .{});
        main_tests.root_module.linkFramework("VideoToolbox", .{});
        main_tests.root_module.linkFramework("CoreMedia", .{});
        main_tests.root_module.linkFramework("CoreVideo", .{});
        main_tests.root_module.linkFramework("ImageIO", .{});
        main_tests.root_module.linkFramework("CoreGraphics", .{});
        main_tests.root_module.linkFramework("IOSurface", .{});
    }

    const cpu_isa_audit_step = b.step("cpu-isa-audit", "Verify x86_64 AVX2/AVX-512 SIMD object and binary ISA separation");
    if (target.result.cpu.arch == .x86_64) {
        const cpu_avx2_target = b.resolveTargetQuery(.{
            .cpu_arch = .x86_64,
            .os_tag = target.result.os.tag,
            .abi = target.result.abi,
            .cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64_v3 },
        });
        const cpu_avx512_target = b.resolveTargetQuery(.{
            .cpu_arch = .x86_64,
            .os_tag = target.result.os.tag,
            .abi = target.result.abi,
            .cpu_model = .{ .explicit = &std.Target.x86.cpu.skylake_avx512 },
            .cpu_features_add = std.Target.x86.featureSet(&.{.avx512vnni}),
        });
        const codebooks_avx2_mod = b.createModule(.{
            .root_source_file = b.path("src/cpu/codebooks.zig"),
            .target = cpu_avx2_target,
            .optimize = .ReleaseFast,
        });
        const codebooks_avx512_mod = b.createModule(.{
            .root_source_file = b.path("src/cpu/codebooks.zig"),
            .target = cpu_avx512_target,
            .optimize = .ReleaseFast,
        });
        const cpu_avx2_obj = b.addObject(.{
            .name = "cpu_avx2",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/cpu/entry_avx2.zig"),
                .target = cpu_avx2_target,
                .optimize = .ReleaseFast,
                .imports = &.{
                    .{ .name = "codebooks", .module = codebooks_avx2_mod },
                },
            }),
        });
        cpu_avx2_obj.use_llvm = true;
        const cpu_avx512_obj = b.addObject(.{
            .name = "cpu_avx512",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/cpu/entry_avx512.zig"),
                .target = cpu_avx512_target,
                .optimize = .ReleaseFast,
                .imports = &.{
                    .{ .name = "codebooks", .module = codebooks_avx512_mod },
                },
            }),
        });
        cpu_avx512_obj.use_llvm = true;
        exe.root_module.addObject(cpu_avx2_obj);
        exe.root_module.addObject(cpu_avx512_obj);
        main_tests.root_module.addObject(cpu_avx2_obj);
        main_tests.root_module.addObject(cpu_avx512_obj);

        const cpu_audit_cmd = b.addSystemCommand(&.{
            "python3",
            "tools/check_cpu_isa.py",
            "--llvm-objdump",
            b.fmt("{s}/llvm-objdump", .{llvm_bin}),
        });
        cpu_audit_cmd.addArg("--obj-avx2");
        cpu_audit_cmd.addFileArg(cpu_avx2_obj.getEmittedBin());
        cpu_audit_cmd.addArg("--obj-avx512");
        cpu_audit_cmd.addFileArg(cpu_avx512_obj.getEmittedBin());
        cpu_audit_cmd.addArg("--bin");
        cpu_audit_cmd.addFileArg(exe.getEmittedBin());
        cpu_isa_audit_step.dependOn(&cpu_audit_cmd.step);
    }

    b.installArtifact(exe);
    const install_engine = b.addInstallBinFile(exe.getEmittedBin(), if (is_windows_target) "hix2.exe" else "hix2");
    b.getInstallStep().dependOn(&install_engine.step);
    const elf_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/hal/elf_hsaco.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const aql_graph_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/hal/aql_graph.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const hal_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/hal/hal.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const vulkan_hal_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/hal/vulkan_hal.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const kernel_bundle_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/hal/kernel_bundle.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const arch_policy_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/hal/arch_policy.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    const sdma_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/hal/sdma.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const init_config_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/cli/init_config.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const st_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/safetensors.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const hi2_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/hi2_repack.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "build_options", .module = build_options_mod },
                .{ .name = "codebooks", .module = codebooks_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const hi2_v5_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/hi2_v5.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "build_options", .module = build_options_mod },
                .{ .name = "codebooks", .module = codebooks_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const hi2_v6_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/hi2_v6.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const hi2_v6_profiles_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/hi2_v6_profiles.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "hi2_v6", .module = hi2_v6_tests.root_module },
            },
        }),
    });
    const vocab_head_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/vocab_head.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const model_config_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/model_config.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const glp_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/glp.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const util_tests = b.addTest(.{
        .root_module = util_mod,
    });
    const qwen4_ngram_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/model/qwen4/ngram.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const kir_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/kir/main.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    kir_tests.use_llvm = true;
    const tp_policy_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/sched/tp_policy.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    const mxfp_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/quant/mxfp.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const hi2_v7_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/hi2_v7_unit_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const engram_prefetch_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/mem/engram_prefetch.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const gguf_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/gguf.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const ggml_quant_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/ggml_quant.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "codebooks", .module = codebooks_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const iq4_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/iq4.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "codebooks", .module = codebooks_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const fitq_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/fitq.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const fitq2_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/fitq2.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const tmac_lut_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/cpu/tmac_lut.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const solospec_adapter_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/loader/solospec_adapter.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const solospec_core_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/spec/solospec_core.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const mtp_core_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/spec/mtp_core.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const dflash2_core_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/spec/dflash2_core.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const hi2_v6_twopass_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/model/hi2_v6_twopass.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const step_pipeline_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/sched/step_pipeline.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const wait_queue_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/sched/wait_queue.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const lean_attn_sched_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/gpu/lean_attn_sched.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const grammar_mask_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/server/grammar_mask.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const spec_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/spec/spec.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const spec_verify_core_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/spec/verify_core.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const spec_rollback_core_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/spec/rollback_core.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
            },
        }),
    });
    const spec_depth_controller_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/spec/depth_controller.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const spec_dspine_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/spec_dspine_test.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const spotlight_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/spotlight_test.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    const test_spotlight_step = b.step("test-spotlight", "Run Spotlight unit tests on host");
    test_spotlight_step.dependOn(&b.addRunArtifact(spotlight_tests).step);

    const kv_o1_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/kv_o1_entry.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "build_options", .module = build_options_mod },
            },
        }),
    });
    kv_o1_tests.root_module.addAnonymousImport("blit_copy_rdna1_hsaco", .{ .root_source_file = empty_blit });
    kv_o1_tests.root_module.addAnonymousImport("blit_copy_rdna2_hsaco", .{ .root_source_file = empty_blit });
    kv_o1_tests.root_module.addAnonymousImport("blit_copy_rdna3_hsaco", .{ .root_source_file = empty_blit });
    if (build_metal) {
        const objc_flags = [_][]const u8{ "-fobjc-arc", "-O2", "-Wall", "-Wextra" };
        kv_o1_tests.root_module.addIncludePath(b.path("src"));
        kv_o1_tests.root_module.addCSourceFiles(.{ .files = &.{ "src/hal/metal_bridge.m", "src/hal/metal_media.m" }, .flags = &objc_flags });
        kv_o1_tests.root_module.linkFramework("Foundation", .{});
        kv_o1_tests.root_module.linkFramework("Metal", .{});
        kv_o1_tests.root_module.linkFramework("IOKit", .{});
        kv_o1_tests.root_module.linkFramework("VideoToolbox", .{});
        kv_o1_tests.root_module.linkFramework("CoreMedia", .{});
        kv_o1_tests.root_module.linkFramework("CoreVideo", .{});
        kv_o1_tests.root_module.linkFramework("ImageIO", .{});
        kv_o1_tests.root_module.linkFramework("CoreGraphics", .{});
        kv_o1_tests.root_module.linkFramework("IOSurface", .{});
    }
    kv_o1_tests.use_llvm = true;
    const kv_o1_test_step = b.step("kv-o1-test", "Run KirKvO1 host unit tests");
    kv_o1_test_step.dependOn(&b.addRunArtifact(kv_o1_tests).step);

    const kv_o1_smoke_mod = b.createModule(.{
        .root_source_file = b.path("src/kv_o1_entry.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "abi", .module = abi_mod },
            .{ .name = "build_options", .module = build_options_mod },
        },
    });
    kv_o1_smoke_mod.addAnonymousImport("blit_copy_rdna1_hsaco", .{ .root_source_file = blit_rdna1 orelse empty_blit });
    kv_o1_smoke_mod.addAnonymousImport("blit_copy_rdna2_hsaco", .{ .root_source_file = blit_rdna2 orelse empty_blit });
    kv_o1_smoke_mod.addAnonymousImport("blit_copy_rdna3_hsaco", .{ .root_source_file = blit_rdna3 orelse empty_blit });
    if (build_metal) {
        const objc_flags = [_][]const u8{ "-fobjc-arc", "-O2", "-Wall", "-Wextra" };
        kv_o1_smoke_mod.addIncludePath(b.path("src"));
        kv_o1_smoke_mod.addCSourceFiles(.{ .files = &.{ "src/hal/metal_bridge.m", "src/hal/metal_media.m" }, .flags = &objc_flags });
        kv_o1_smoke_mod.linkFramework("Foundation", .{});
        kv_o1_smoke_mod.linkFramework("Metal", .{});
        kv_o1_smoke_mod.linkFramework("IOKit", .{});
        kv_o1_smoke_mod.linkFramework("VideoToolbox", .{});
        kv_o1_smoke_mod.linkFramework("CoreMedia", .{});
        kv_o1_smoke_mod.linkFramework("CoreVideo", .{});
        kv_o1_smoke_mod.linkFramework("ImageIO", .{});
        kv_o1_smoke_mod.linkFramework("CoreGraphics", .{});
        kv_o1_smoke_mod.linkFramework("IOSurface", .{});
    }
    const kv_o1_smoke_exe = b.addExecutable(.{
        .name = "kv-o1-smoke",
        .root_module = kv_o1_smoke_mod,
    });
    kv_o1_smoke_exe.use_llvm = true;
    const kv_o1_smoke_inst = b.addInstallArtifact(kv_o1_smoke_exe, .{});
    const kv_o1_smoke_step = b.step("kv-o1-smoke", "Build standalone KirKvO1 GPU parity smoke binary");
    kv_o1_smoke_step.dependOn(&kv_o1_smoke_inst.step);

    const modernbert_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/modernbert_test.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "abi", .module = abi_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    modernbert_tests.use_llvm = true;
    const modernbert_test_step = b.step("modernbert-test", "Run ModernBERT / Spotlight Option B unit tests");
    modernbert_test_step.dependOn(&b.addRunArtifact(modernbert_tests).step);

    const exlr8_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/exlr8_test_entry.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    exlr8_tests.use_llvm = true;
    const exlr8_test_step = b.step("exlr8-test", "Run EXLR8 v5 loader, overlay validation, and CPU oracle unit tests");
    exlr8_test_step.dependOn(&b.addRunArtifact(exlr8_tests).step);
    const hy41_mod = b.createModule(.{
        .root_source_file = b.path("src/hy41_test_entry.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "abi", .module = abi_mod },
            .{ .name = "build_options", .module = build_options_mod },
            .{ .name = "codebooks", .module = codebooks_mod },
            .{ .name = "util", .module = util_mod },
        },
    });
    const hy41_tests = b.addTest(.{ .root_module = hy41_mod });
    hy41_tests.use_llvm = true;
    if (build_metal) {
        const objc_flags = [_][]const u8{ "-fobjc-arc", "-O2", "-Wall", "-Wextra" };
        hy41_mod.addIncludePath(b.path("src"));
        hy41_mod.addCSourceFiles(.{ .files = &.{ "src/hal/metal_bridge.m", "src/hal/metal_media.m" }, .flags = &objc_flags });
        hy41_mod.linkFramework("Foundation", .{});
        hy41_mod.linkFramework("Metal", .{});
        hy41_mod.linkFramework("IOKit", .{});
        hy41_mod.linkFramework("VideoToolbox", .{});
        hy41_mod.linkFramework("CoreMedia", .{});
        hy41_mod.linkFramework("CoreVideo", .{});
        hy41_mod.linkFramework("ImageIO", .{});
        hy41_mod.linkFramework("CoreGraphics", .{});
        hy41_mod.linkFramework("IOSurface", .{});
    }
    const hy41_test_step = b.step("hy41-test", "Run Hy4.1-Flash-INT4 + DFly2.1 loader, Engram, and CPU oracle unit tests");
    hy41_test_step.dependOn(&b.addRunArtifact(hy41_tests).step);
    test_step.dependOn(&b.addRunArtifact(hy41_tests).step);
    const check_isa_tests = b.addSystemCommand(&.{ "python3", "kernels/test_check_isa.py" });
    test_step.dependOn(&check_isa_tests.step);
    test_step.dependOn(&kir_verify_graph.step);
    test_step.dependOn(&b.addRunArtifact(kir_tests).step);
    test_step.dependOn(&b.addRunArtifact(tp_policy_tests).step);
    const pp_plan_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/sched/pp_plan.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    pp_plan_tests.use_llvm = true;
    test_step.dependOn(&b.addRunArtifact(pp_plan_tests).step);
    const inkling2_router_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/model/inkling2/router_parity_test.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    inkling2_router_tests.use_llvm = true;
    test_step.dependOn(&b.addRunArtifact(inkling2_router_tests).step);
    const pd_protocol_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/pd/protocol.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    pd_protocol_tests.use_llvm = true;
    test_step.dependOn(&b.addRunArtifact(pd_protocol_tests).step);
    const pd_registry_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/pd/registry.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    pd_registry_tests.use_llvm = true;
    test_step.dependOn(&b.addRunArtifact(pd_registry_tests).step);
    const pd_local_sdma_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/pd_local_test_entry.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    pd_local_sdma_tests.use_llvm = true;
    test_step.dependOn(&b.addRunArtifact(pd_local_sdma_tests).step);
    const router_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/router_test_entry.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    router_tests.use_llvm = true;
    test_step.dependOn(&b.addRunArtifact(router_tests).step);
    const main_test_step = b.step("main-test", "Run host main unit tests");
    main_test_step.dependOn(&b.addRunArtifact(main_tests).step);
    if (target.result.os.tag == .linux) {
        test_step.dependOn(&b.addRunArtifact(main_tests).step);
    }
    test_step.dependOn(&b.addRunArtifact(elf_tests).step);
    test_step.dependOn(&b.addRunArtifact(aql_graph_tests).step);
    test_step.dependOn(&b.addRunArtifact(hal_tests).step);
    test_step.dependOn(&b.addRunArtifact(vulkan_hal_tests).step);
    test_step.dependOn(&b.addRunArtifact(kernel_bundle_tests).step);
    test_step.dependOn(&b.addRunArtifact(arch_policy_tests).step);
    test_step.dependOn(&b.addRunArtifact(sdma_tests).step);
    test_step.dependOn(&b.addRunArtifact(init_config_tests).step);
    test_step.dependOn(&b.addRunArtifact(st_tests).step);
    test_step.dependOn(&b.addRunArtifact(hi2_tests).step);
    test_step.dependOn(&b.addRunArtifact(hi2_v5_tests).step);
    test_step.dependOn(&b.addRunArtifact(hi2_v6_tests).step);
    test_step.dependOn(&b.addRunArtifact(hi2_v6_profiles_tests).step);
    test_step.dependOn(&b.addRunArtifact(hi2_v6_twopass_tests).step);
    test_step.dependOn(&b.addRunArtifact(vocab_head_tests).step);
    test_step.dependOn(&b.addRunArtifact(gguf_tests).step);
    test_step.dependOn(&b.addRunArtifact(ggml_quant_tests).step);
    test_step.dependOn(&b.addRunArtifact(iq4_tests).step);
    test_step.dependOn(&b.addRunArtifact(fitq_tests).step);
    test_step.dependOn(&b.addRunArtifact(fitq2_tests).step);
    test_step.dependOn(&b.addRunArtifact(tmac_lut_tests).step);
    test_step.dependOn(&b.addRunArtifact(solospec_adapter_tests).step);
    test_step.dependOn(&b.addRunArtifact(solospec_core_tests).step);
    test_step.dependOn(&b.addRunArtifact(mtp_core_tests).step);
    test_step.dependOn(&b.addRunArtifact(dflash2_core_tests).step);
    test_step.dependOn(&b.addRunArtifact(model_config_tests).step);
    test_step.dependOn(&b.addRunArtifact(glp_tests).step);
    if (target.result.os.tag == .linux) {
        test_step.dependOn(&b.addRunArtifact(util_tests).step);
        test_step.dependOn(&b.addRunArtifact(qwen4_ngram_tests).step);
    }
    test_step.dependOn(&b.addRunArtifact(mxfp_tests).step);
    test_step.dependOn(&b.addRunArtifact(hi2_v7_tests).step);
    test_step.dependOn(&b.addRunArtifact(engram_prefetch_tests).step);
    test_step.dependOn(&b.addRunArtifact(step_pipeline_tests).step);
    test_step.dependOn(&b.addRunArtifact(wait_queue_tests).step);
    test_step.dependOn(&b.addRunArtifact(lean_attn_sched_tests).step);
    test_step.dependOn(&b.addRunArtifact(grammar_mask_tests).step);
    test_step.dependOn(&b.addRunArtifact(spec_tests).step);
    test_step.dependOn(&b.addRunArtifact(spec_verify_core_tests).step);
    test_step.dependOn(&b.addRunArtifact(spec_rollback_core_tests).step);
    test_step.dependOn(&b.addRunArtifact(spec_depth_controller_tests).step);
    test_step.dependOn(&b.addRunArtifact(spec_dspine_tests).step);
    const kir_persistent_host_test = b.addExecutable(.{
        .name = "test_kir_persistent_host",
        .root_module = b.createModule(.{
            .target = b.graph.host,
            .optimize = optimize,
            .link_libcpp = true,
        }),
    });
    kir_persistent_host_test.root_module.addIncludePath(b.path("kernels/hip/common"));
    kir_persistent_host_test.root_module.addCSourceFiles(.{
        .files = &.{"kernels/hip/common/test_kir_persistent_host.cpp"},
        .flags = &.{ "-std=c++17", "-DHIX2_KIR_HOST_TEST=1" },
    });
    test_step.dependOn(&b.addRunArtifact(kir_persistent_host_test).step);
    test_step.dependOn(&b.addRunArtifact(spotlight_tests).step);
    test_step.dependOn(&b.addRunArtifact(modernbert_tests).step);
    test_step.dependOn(&b.addRunArtifact(exlr8_tests).step);
    test_step.dependOn(&b.addRunArtifact(kv_o1_tests).step);

    // Surgical per-subsystem incremental test targets (§20).
    // Reuse existing compiled test artifacts without altering default `test` or `main-test`.
    const test_hal_step = b.step("test-hal", "Run HAL unit tests (elf_hsaco, aql_graph, hal, vulkan_hal, kernel_bundle, arch_policy, sdma)");
    test_hal_step.dependOn(&b.addRunArtifact(elf_tests).step);
    test_hal_step.dependOn(&b.addRunArtifact(aql_graph_tests).step);
    test_hal_step.dependOn(&b.addRunArtifact(hal_tests).step);
    test_hal_step.dependOn(&b.addRunArtifact(vulkan_hal_tests).step);
    test_hal_step.dependOn(&b.addRunArtifact(kernel_bundle_tests).step);
    test_hal_step.dependOn(&b.addRunArtifact(arch_policy_tests).step);
    test_hal_step.dependOn(&b.addRunArtifact(sdma_tests).step);

    const test_mem_step = b.step("test-mem", "Run memory/KV/Engram subsystem unit tests");
    test_mem_step.dependOn(&b.addRunArtifact(engram_prefetch_tests).step);
    test_mem_step.dependOn(&b.addRunArtifact(kv_o1_tests).step);

    const test_sched_step = b.step("test-sched", "Run scheduler/topology subsystem unit tests");
    test_sched_step.dependOn(&b.addRunArtifact(tp_policy_tests).step);
    test_sched_step.dependOn(&b.addRunArtifact(pp_plan_tests).step);
    test_sched_step.dependOn(&b.addRunArtifact(step_pipeline_tests).step);
    test_sched_step.dependOn(&b.addRunArtifact(wait_queue_tests).step);
    test_sched_step.dependOn(&b.addRunArtifact(lean_attn_sched_tests).step);

    const test_spec_step = b.step("test-spec", "Run speculative decoding subsystem unit tests");
    test_spec_step.dependOn(&b.addRunArtifact(spec_tests).step);
    test_spec_step.dependOn(&b.addRunArtifact(spec_verify_core_tests).step);
    test_spec_step.dependOn(&b.addRunArtifact(spec_rollback_core_tests).step);
    test_spec_step.dependOn(&b.addRunArtifact(spec_depth_controller_tests).step);
    test_spec_step.dependOn(&b.addRunArtifact(spec_dspine_tests).step);
    test_spec_step.dependOn(&b.addRunArtifact(solospec_core_tests).step);
    test_spec_step.dependOn(&b.addRunArtifact(mtp_core_tests).step);
    test_spec_step.dependOn(&b.addRunArtifact(dflash2_core_tests).step);

    const test_kir_step = b.step("test-kir", "Run HIX2-KIR compiler, graph verifier, and persistent host tests");
    test_kir_step.dependOn(&kir_verify_graph.step);
    test_kir_step.dependOn(&b.addRunArtifact(kir_tests).step);
    test_kir_step.dependOn(&b.addRunArtifact(kir_persistent_host_test).step);

    const test_pd_step = b.step("test-pd", "Run PD disaggregation protocol, registry, and router unit tests");
    test_pd_step.dependOn(&b.addRunArtifact(pd_protocol_tests).step);
    test_pd_step.dependOn(&b.addRunArtifact(pd_registry_tests).step);
    test_pd_step.dependOn(&b.addRunArtifact(pd_local_sdma_tests).step);
    test_pd_step.dependOn(&b.addRunArtifact(router_tests).step);

    const bench_cold_v7_mod = b.createModule(.{
        .root_source_file = b.path("src/cpu/cold_expert_v7.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "codebooks", .module = codebooks_mod },
            .{ .name = "util", .module = util_mod },
        },
    });
    const bench_hybrid_deque_mod = b.createModule(.{
        .root_source_file = b.path("src/cpu/hybrid_deque.zig"),
        .target = target,
        .optimize = optimize,
    });
    const bench_cpu_tail_fitq2 = b.addExecutable(.{
        .name = "bench_cpu_tail_fitq2",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/bench_cpu_tail_fitq2.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "cold_v7", .module = bench_cold_v7_mod },
                .{ .name = "hybrid_deque", .module = bench_hybrid_deque_mod },
                .{ .name = "util", .module = util_mod },
            },
        }),
    });
    bench_cpu_tail_fitq2.use_llvm = true;
    const bench_cpu_tail_fitq2_install = b.addInstallArtifact(bench_cpu_tail_fitq2, .{});
    const bench_cpu_tail_fitq2_step = b.step("bench-cpu-tail-fitq2", "Build standalone FITQ 2.0 batched CPU cold-expert microbench");
    bench_cpu_tail_fitq2_step.dependOn(&bench_cpu_tail_fitq2_install.step);
}
