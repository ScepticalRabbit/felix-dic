// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");

const ExeEntry = struct {
    step_name: []const u8,
    exe_name: []const u8,
    description: []const u8,
    source_path: []const u8,
};

const TestEntry = struct {
    step_name: []const u8,
    description: []const u8,
    source_path: []const u8,
};

fn configureModuleLinks(b: *std.Build, mod: *std.Build.Module) void {
    mod.addIncludePath(b.path("src/felix/c"));
    mod.addCSourceFile(.{
        .file = b.path("src/felix/c/pocketfft_wrapper.cpp"),
        .flags = &.{ "-std=c++17", "-O3", "-fno-sanitize=undefined" },
    });
    mod.link_libc = true;
    mod.link_libcpp = true;
    mod.linkSystemLibrary("tiff", .{});
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(
        bool,
        "strip",
        "Omit debug information from built binaries",
    ) orelse false;

    const lagomath_dep = b.dependency("lagomath", .{
        .target = target,
        .optimize = optimize,
    });
    const lagomath_module = lagomath_dep.module("lagomath");

    const felix_module = b.addModule("felix", .{
        .root_source_file = b.path("src/felix/zig/felix.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "lagomath", .module = lagomath_module },
        },
    });
    configureModuleLinks(b, felix_module);

    const tests = [_]TestEntry{
        .{
            .step_name = "test-unit",
            .description = "Run native unit and synthetic DIC tests",
            .source_path = "src/test_unit.zig",
        },
        .{
            .step_name = "test-parity",
            .description = "Run pyvale 2D DIC parity test suite",
            .source_path = "src/test_parity.zig",
        },
    };

    const all_tests_step = b.step("test", "Run unit tests");
    for (tests) |entry| {
        const test_mod = b.createModule(.{
            .root_source_file = b.path(entry.source_path),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .imports = &.{
                .{ .name = "felix", .module = felix_module },
                .{ .name = "lagomath", .module = lagomath_module },
            },
        });
        const test_exe = b.addTest(.{ .root_module = test_mod });
        const run_test = b.addRunArtifact(test_exe);
        const test_step = b.step(entry.step_name, entry.description);
        test_step.dependOn(&run_test.step);
        if (std.mem.eql(u8, entry.step_name, "test-unit")) {
            all_tests_step.dependOn(&run_test.step);
        }
    }

    const examples = [_]ExeEntry{
        .{
            .step_name = "ex02",
            .exe_name = "ex02_plate_with_hole",
            .description = "Run ex02 2D plate with a hole example",
            .source_path = "src/ex02_plate_with_hole.zig",
        },
        .{
            .step_name = "ex04",
            .exe_name = "ex04_dic_challenge",
            .description = "Run ex04 2D DIC Challenge 2.0 example",
            .source_path = "src/ex04_dic_challenge.zig",
        },
        .{
            .step_name = "ex06",
            .exe_name = "ex06_incremental",
            .description = "Run ex06 2D incremental DIC example",
            .source_path = "src/ex06_incremental.zig",
        },
        .{
            .step_name = "ex11",
            .exe_name = "ex11_crack_detection",
            .description = "Run ex11 2D crack detection displacement example",
            .source_path = "src/ex11_crack_detection.zig",
        },
        .{
            .step_name = "bench-ex04",
            .exe_name = "bench_ex04_dic_challenge",
            .description = "Run ex04 DIC Challenge performance benchmark",
            .source_path = "src/bench_ex04_dic_challenge.zig",
        },
        .{
            .step_name = "bench-ex02",
            .exe_name = "bench_ex02_plate_with_hole",
            .description = "Run ex02 plate with a hole performance benchmark",
            .source_path = "src/bench_ex02_plate_with_hole.zig",
        },
    };

    for (examples) |entry| {
        const exe_mod = b.createModule(.{
            .root_source_file = b.path(entry.source_path),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .imports = &.{
                .{ .name = "felix", .module = felix_module },
                .{ .name = "lagomath", .module = lagomath_module },
            },
        });
        const exe = b.addExecutable(.{
            .name = entry.exe_name,
            .root_module = exe_mod,
        });
        b.installArtifact(exe);

        const run_cmd = b.addRunArtifact(exe);
        run_cmd.step.dependOn(b.getInstallStep());
        run_cmd.addPassthruArgs();
        const run_step = b.step(entry.step_name, entry.description);
        run_step.dependOn(&run_cmd.step);
    }
}
