const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const metal_default = b.option(
        bool,
        "metal",
        "Enable Metal batch Viterbi by default on macOS CLI builds",
    ) orelse false;
    const is_macos = target.result.os.tag == .macos;
    const is_linux = target.result.os.tag == .linux;
    const build_options = b.addOptions();
    build_options.addOption(bool, "metal_available", is_macos);
    build_options.addOption(bool, "metal_default", is_macos and metal_default);
    build_options.addOption(bool, "kfd_available", is_linux);

    const v6 = b.createModule(.{
        .root_source_file = b.path("../../src/loader/hi2_v6.zig"),
        .target = target,
        .optimize = optimize,
    });
    const sfp = b.createModule(.{
        .root_source_file = b.path("../../src/loader/safetensors_portable.zig"),
        .target = target,
        .optimize = optimize,
    });
    const sfw = b.createModule(.{
        .root_source_file = b.path("../../src/loader/safetensors_write.zig"),
        .target = target,
        .optimize = optimize,
    });
    const sf_shards = b.createModule(.{
        .root_source_file = b.path("../../src/loader/safetensors_shards.zig"),
        .target = target,
        .optimize = optimize,
    });
    sf_shards.addImport("safetensors_write", sfw);
    const quant = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/hi2_v62.zig"),
        .target = target,
        .optimize = optimize,
    });
    quant.addImport("hi2_v6", v6);
    const v6_profiles = b.createModule(.{
        .root_source_file = b.path("../../src/loader/hi2_v6_profiles.zig"),
        .target = target,
        .optimize = optimize,
    });
    v6_profiles.addImport("hi2_v6", v6);
    const hess = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/hi2_hessian.zig"),
        .target = target,
        .optimize = optimize,
    });
    const translate_abi = b.addTranslateC(.{
        .root_source_file = b.path("../../abi/hix2_abi.h"),
        .target = target,
        .optimize = optimize,
    });
    const abi = translate_abi.createModule();
    const util = b.createModule(.{
        .root_source_file = b.path("../../src/util/util.zig"),
        .target = target,
        .optimize = optimize,
    });
    const codebooks = b.createModule(.{
        .root_source_file = b.path("../../src/cpu/codebooks.zig"),
        .target = target,
        .optimize = optimize,
    });
    const safetensors = b.createModule(.{
        .root_source_file = b.path("../../src/loader/safetensors.zig"),
        .target = target,
        .optimize = optimize,
    });
    const hi2_v5 = b.createModule(.{
        .root_source_file = b.path("../../src/loader/hi2_v5.zig"),
        .target = target,
        .optimize = optimize,
    });
    hi2_v5.addImport("abi", abi);
    hi2_v5.addImport("codebooks", codebooks);
    hi2_v5.addImport("util", util);
    const arch_spec = b.createModule(.{
        .root_source_file = b.path("../../src/gpu/arch_spec.zig"),
        .target = target,
        .optimize = optimize,
    });
    const kir_plan = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/kir_plan.zig"),
        .target = target,
        .optimize = optimize,
    });
    kir_plan.addImport("arch_spec", arch_spec);
    kir_plan.addImport("hi2_v6", v6);
    const kir_compute = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/kir_compute.zig"),
        .target = target,
        .optimize = optimize,
    });
    const verify_mod = b.createModule(.{
        .root_source_file = b.path("verify.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos,
    });
    verify_mod.addImport("hi2_v6", v6);
    verify_mod.addImport("safetensors_portable", sfp);
    verify_mod.addImport("safetensors_write", sfw);
    const dequant_mod = b.createModule(.{
        .root_source_file = b.path("dequant.zig"),
        .target = target,
        .optimize = optimize,
    });
    dequant_mod.addImport("hi2_v6", v6);
    dequant_mod.addImport("safetensors_portable", sfp);
    dequant_mod.addImport("safetensors_write", sfw);
    const port_codecs_extra = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/codecs_extra.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_qad_v6 = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/qad_v6.zig"),
        .target = target,
        .optimize = optimize,
    });
    port_qad_v6.addImport("hi2_v6", v6);
    port_qad_v6.addImport("kir_compute", kir_compute);
    port_qad_v6.addImport("safetensors_write", sfw);
    const port_calib = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/calib.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_streaming_v6 = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/streaming_v6.zig"),
        .target = target,
        .optimize = optimize,
    });
    port_streaming_v6.addImport("hi2_v6", v6);
    port_streaming_v6.addImport("hi2_v6_profiles", v6_profiles);
    const port_moe_transform = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/moe_transform.zig"),
        .target = target,
        .optimize = optimize,
    });
    const port_pipeline = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/pipeline.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const port_export_quality = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/export_quality.zig"),
        .target = target,
        .optimize = optimize,
    });
    port_export_quality.addImport("hi2_v6", v6);
    port_export_quality.addImport("hi2_v6_profiles", v6_profiles);
    const port_conformance = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/conformance.zig"),
        .target = target,
        .optimize = optimize,
    });
    port_conformance.addImport("hi2_v6", v6);
    port_conformance.addImport("safetensors", safetensors);
    port_conformance.addImport("safetensors_write", sfw);
    port_conformance.addImport("hi2_v5", hi2_v5);
    port_conformance.addImport("kir_compute", kir_compute);
    const port_v5 = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/v5.zig"),
        .target = target,
        .optimize = optimize,
    });
    port_v5.addImport("hi2_v5", hi2_v5);
    port_v5.addImport("kir_compute", kir_compute);
    const port_hi4 = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/hi4.zig"),
        .target = target,
        .optimize = optimize,
    });
    port_hi4.addImport("hi2_v6", v6);
    port_hi4.addImport("hi2_v6_profiles", v6_profiles);
    port_hi4.addImport("kir_compute", kir_compute);
    const port_mod = b.createModule(.{
        .root_source_file = b.path("../../src/quantizer/port/mod.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    port_mod.addImport("hi2_v6", v6);
    port_mod.addImport("hi2_v6_profiles", v6_profiles);
    port_mod.addImport("safetensors", safetensors);
    port_mod.addImport("safetensors_write", sfw);
    port_mod.addImport("hi2_v5", hi2_v5);
    // The root executable also pulls hi2_v62, which owns
    // src/quantizer/kir_compute.zig through a relative import. Give the
    // aggregate port module an isolated copy so both can share one build.
    const port_kir_src = b.addWriteFiles().addCopyFile(
        b.path("../../src/quantizer/kir_compute.zig"),
        "kir_compute.zig",
    );
    const port_kir = b.createModule(.{
        .root_source_file = port_kir_src,
        .target = target,
        .optimize = optimize,
    });
    port_mod.addImport("kir_compute", port_kir);
    const root = b.createModule(.{
        .root_source_file = b.path("main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = is_macos,
    });
    root.addImport("hi2_v6", v6);
    root.addImport("hi2_v6_profiles", v6_profiles);
    root.addImport("hi2_v62", quant);
    root.addImport("hi2_hessian", hess);
    root.addImport("kir_compute", kir_compute);
    root.addImport("port_mod", port_mod);
    root.addImport("verify", verify_mod);
    root.addImport("dequant", dequant_mod);
    root.addImport("safetensors_portable", sfp);
    root.addImport("safetensors_write", sfw);
    root.addImport("safetensors_shards", sf_shards);
    root.addImport("build_options", build_options.createModule());
    if (is_macos) {
        root.addCSourceFile(.{
            .file = b.path("../../tools/kir-metal/metal_batch.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        root.addCSourceFile(.{
            .file = b.path("../../tools/kir-metal/metal_hessian_accum.m"),
            .flags = &.{ "-fobjc-arc", "-fblocks" },
            .language = .objective_c,
        });
        root.linkFramework("Metal", .{ .needed = true });
        root.linkFramework("Foundation", .{ .needed = true });
        root.linkFramework("QuartzCore", .{ .needed = true });
        root.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    }
    const exe = b.addExecutable(.{ .name = "hi2-zig", .root_module = root });
    b.installArtifact(exe);

    // Keep the pure compute module compiled by the default `zig build` step
    // even though no production kernel imports it yet.
    const kir_compute_check = b.addObject(.{
        .name = "kir_compute_check",
        .root_module = kir_compute,
    });
    b.getInstallStep().dependOn(&kir_compute_check.step);

    const tests = b.addTest(.{ .root_module = root });
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run quantizer core tests");
    test_step.dependOn(&run_tests.step);

    const kir_compute_tests = b.addTest(.{ .root_module = kir_compute });
    const run_kir_compute_tests = b.addRunArtifact(kir_compute_tests);
    test_step.dependOn(&run_kir_compute_tests.step);

    const hi2_v62_tests = b.addTest(.{ .root_module = quant });
    const run_hi2_v62_tests = b.addRunArtifact(hi2_v62_tests);
    test_step.dependOn(&run_hi2_v62_tests.step);

    const profile_tests = b.addTest(.{ .root_module = v6_profiles });
    const run_profile_tests = b.addRunArtifact(profile_tests);
    test_step.dependOn(&run_profile_tests.step);

    const shard_test_mod = b.createModule(.{
        .root_source_file = b.path("shard_test.zig"),
        .target = target,
        .optimize = optimize,
    });
    shard_test_mod.addImport("safetensors_shards", sf_shards);
    const shard_tests = b.addTest(.{ .root_module = shard_test_mod });
    const run_shard_tests = b.addRunArtifact(shard_tests);
    test_step.dependOn(&run_shard_tests.step);

    const port_codecs_extra_tests = b.addTest(.{ .root_module = port_codecs_extra });
    test_step.dependOn(&b.addRunArtifact(port_codecs_extra_tests).step);
    const port_qad_v6_tests = b.addTest(.{ .root_module = port_qad_v6 });
    test_step.dependOn(&b.addRunArtifact(port_qad_v6_tests).step);
    const port_calib_tests = b.addTest(.{ .root_module = port_calib });
    test_step.dependOn(&b.addRunArtifact(port_calib_tests).step);
    const port_streaming_v6_tests = b.addTest(.{ .root_module = port_streaming_v6 });
    test_step.dependOn(&b.addRunArtifact(port_streaming_v6_tests).step);
    const port_moe_transform_tests = b.addTest(.{ .root_module = port_moe_transform });
    test_step.dependOn(&b.addRunArtifact(port_moe_transform_tests).step);
    const port_pipeline_tests = b.addTest(.{ .root_module = port_pipeline });
    test_step.dependOn(&b.addRunArtifact(port_pipeline_tests).step);
    const port_export_quality_tests = b.addTest(.{ .root_module = port_export_quality });
    test_step.dependOn(&b.addRunArtifact(port_export_quality_tests).step);
    const port_conformance_tests = b.addTest(.{ .root_module = port_conformance });
    test_step.dependOn(&b.addRunArtifact(port_conformance_tests).step);
    const port_v5_tests = b.addTest(.{ .root_module = port_v5 });
    test_step.dependOn(&b.addRunArtifact(port_v5_tests).step);
    const port_hi4_tests = b.addTest(.{ .root_module = port_hi4 });
    test_step.dependOn(&b.addRunArtifact(port_hi4_tests).step);
    const port_mod_tests = b.addTest(.{ .root_module = port_mod });
    test_step.dependOn(&b.addRunArtifact(port_mod_tests).step);

    const verify_tests = b.addTest(.{ .root_module = verify_mod });
    const run_verify_tests = b.addRunArtifact(verify_tests);
    test_step.dependOn(&run_verify_tests.step);

    if (is_linux) {
        const kfd_options = b.addOptions();
        kfd_options.addOption([]const u8, "gpu_arch", "gfx1030");
        kfd_options.addOption([]const []const u8, "gpu_arches", &.{"gfx1030"});
        const kfd_build_options = kfd_options.createModule();
        const empty_blit = b.addWriteFiles().add("empty_kfd_blit.hsaco", "");

        const kfd_hal = b.createModule(.{
            .root_source_file = b.path("../../src/hal/kfd_aql.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        kfd_hal.addImport("build_options", kfd_build_options);
        kfd_hal.addAnonymousImport("blit_copy_rdna2_hsaco", .{ .root_source_file = empty_blit });
        kfd_hal.addAnonymousImport("blit_copy_rdna3_hsaco", .{ .root_source_file = empty_blit });

        const kfd_backend_mod = b.createModule(.{
            .root_source_file = b.path("kfd_backend.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        kfd_backend_mod.addImport("kfd_aql", kfd_hal);

        const kfd_encoder_mod = b.createModule(.{
            .root_source_file = b.path("kfd_encoder.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        kfd_encoder_mod.addImport("kfd_backend", kfd_backend_mod);
        kfd_encoder_mod.addImport("hi2_v62", quant);
        kfd_encoder_mod.addImport("kir_plan", kir_plan);
        root.addImport("kfd_encoder", kfd_encoder_mod);

        const kfd_tests = b.addTest(.{ .root_module = kfd_backend_mod });
        const run_kfd = b.addRunArtifact(kfd_tests);
        const kfd_step = b.step("kfd-test", "Compile KFD/AQL rocmless backend (Linux target)");
        kfd_step.dependOn(&run_kfd.step);
    }
}
