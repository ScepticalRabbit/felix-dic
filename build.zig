// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const buildoptions = @import("src/felix/zig/buildoptions.zig");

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

    const defaults: buildoptions.Options = .{};
    const simd_opt = b.option(
        buildoptions.SimdMode,
        "simd",
        "SIMD mode: on or off",
    ) orelse defaults.simd;
    const simd_width_opt = b.option(
        u32,
        "simd-vector-width",
        "SIMD vector width (0 to use default for precision)",
    ) orelse defaults.simd_vector_width;
    const bspline_simd_opt = b.option(
        buildoptions.BsplineSimdMode,
        "bspline-simd",
        "B-spline SIMD mode: inner or outer",
    ) orelse defaults.bspline_simd;
    const rg_simd_width_opt = b.option(
        u32,
        "rg-simd-width",
        "SIMD batch width for reliability_simd (2 or 4)",
    ) orelse defaults.rg_simd_width;

    const opts = b.addOptions();
    opts.addOption(buildoptions.Options, "values", .{
        .precision = defaults.precision,
        .simd = simd_opt,
        .simd_vector_width = simd_width_opt,
        .bspline_simd = bspline_simd_opt,
        .rg_simd_width = rg_simd_width_opt,
    });
    const build_options_mod = opts.createModule();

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
            .{ .name = "build_options", .module = build_options_mod },
        },
    });
    configureModuleLinks(b, felix_module);

    const abi_module = b.createModule(.{
        .root_source_file = b.path("src/felix/zig/c_felix.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .pic = true,
        .imports = &.{.{ .name = "felix", .module = felix_module }},
    });
    const python_dynamic = b.addLibrary(.{
        .name = "c_felix",
        .linkage = .dynamic,
        .root_module = abi_module,
    });
    python_dynamic.install_name = "@rpath/libc_felix.dylib";
    const dynamic_install = b.addInstallArtifact(python_dynamic, .{
        .dest_dir = .{ .override = .prefix },
        .implib_dir = if (target.result.os.tag == .windows)
            .{ .override = .prefix }
        else
            .disabled,
    });
    b.step("python-library", "Build the shared Felix Python library").dependOn(&dynamic_install.step);

    const tests = [_]TestEntry{
        .{
            .step_name = "test-parity",
            .description = "Run pyvale 2D DIC parity test suite",
            .source_path = "src/test_parity.zig",
        },
        .{
            .step_name = "test-strain",
            .description = "Run pyvale 2D/3D strain parity test suite",
            .source_path = "src/test_strain_parity.zig",
        },
        .{
            .step_name = "test-stereo",
            .description = "Run pyvale 3D stereo DIC parity test suite",
            .source_path = "src/test_stereo_parity.zig",
        },
    };

    const unit_test = b.addTest(.{ .root_module = felix_module });
    const run_unit = b.addRunArtifact(unit_test);
    b.step("test-unit", "Run native unit and synthetic DIC tests").dependOn(&run_unit.step);
    b.step("test", "Run unit tests").dependOn(&run_unit.step);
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
    }

    const examples = [_]ExeEntry{
        .{
            .step_name = "ex02",
            .exe_name = "ex02_plate_with_hole",
            .description = "Run ex02 2D plate with a hole example",
            .source_path = "src/ex02_plate_with_hole.zig",
        },
        .{
            .step_name = "ex03",
            .exe_name = "ex03_plate_with_hole_strain",
            .description = "Run ex03 2D plate with a hole strain example",
            .source_path = "src/ex03_plate_with_hole_strain.zig",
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
            .step_name = "ex09",
            .exe_name = "ex09_stereo_platehole",
            .description = "Run ex09 3D stereo plate with a hole example",
            .source_path = "src/ex09_stereo_platehole.zig",
        },
        .{
            .step_name = "ex10",
            .exe_name = "ex10_dic_chal",
            .description = "Run ex10 3D stereo DIC Challenge 1.0 example",
            .source_path = "src/ex10_dic_chal.zig",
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
        .{
            .step_name = "bench-strain",
            .exe_name = "bench_strain_2d",
            .description = "Run 2D strain performance benchmark",
            .source_path = "src/bench_strain_2d.zig",
        },
        .{
            .step_name = "bench-stereo",
            .exe_name = "bench_stereo_3d",
            .description = "Run 3D stereo DIC performance benchmark",
            .source_path = "src/bench_stereo_3d.zig",
        },
        .{
            .step_name = "dicstress",
            .exe_name = "run_dicstress",
            .description = "Run dicstress raster vs reliability comparison",
            .source_path = "src/run_dicstress.zig",
        },
    };

    const demos = b.step("run-all-demos", "Run all Felix demos");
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
        const install = b.addInstallArtifact(exe, .{});
        b.getInstallStep().dependOn(&install.step);

        const run_cmd = b.addRunArtifact(exe);
        run_cmd.step.dependOn(&install.step);
        run_cmd.addPassthruArgs();
        const run_step = b.step(entry.step_name, entry.description);
        run_step.dependOn(&run_cmd.step);
        if (std.mem.startsWith(u8, entry.step_name, "ex")) {
            demos.dependOn(&run_cmd.step);
        }
    }
}
