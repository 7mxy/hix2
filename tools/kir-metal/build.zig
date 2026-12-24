const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const targets_mod = b.createModule(.{
        .root_source_file = b.path("targets.zig"),
        .target = target,
        .optimize = optimize,
    });
    const nax_plan_mod = b.createModule(.{
        .root_source_file = b.path("nax_plan.zig"),
        .target = target,
        .optimize = optimize,
    });
    const codec_k0_mod = b.createModule(.{
        .root_source_file = b.path("codec_k0.zig"),
        .target = target,
        .optimize = optimize,
    });
    const host_mod = b.createModule(.{
        .root_source_file = b.path("host.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    host_mod.addCSourceFile(.{
        .file = b.path("metal_host.m"),
        .flags = &.{ "-fobjc-arc", "-fblocks" },
        .language = .objective_c,
    });
    host_mod.linkFramework("Metal", .{ .needed = true });
    host_mod.linkFramework("Foundation", .{ .needed = true });
    host_mod.linkFramework("QuartzCore", .{ .needed = true });
    host_mod.linkSystemLibrary("objc", .{ .needed = true, .use_pkg_config = .no });
    const host_exe = b.addExecutable(.{ .name = "kir-metal-host", .root_module = host_mod });
    host_exe.use_llvm = true;
    b.installArtifact(host_exe);

    const targets_tests = b.addTest(.{ .root_module = targets_mod });
    const nax_plan_tests = b.addTest(.{ .root_module = nax_plan_mod });
    const codec_k0_tests = b.addTest(.{ .root_module = codec_k0_mod });
    const step = b.step("test", "Test kir-metal targets, NAX planner, and U24 K0/K1 parity");
    step.dependOn(&b.addRunArtifact(targets_tests).step);
    step.dependOn(&b.addRunArtifact(nax_plan_tests).step);
    step.dependOn(&b.addRunArtifact(codec_k0_tests).step);
}
