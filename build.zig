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

fn configureModuleLinks(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    tiff_lib_dir: ?[]const u8,
    mod: *std.Build.Module,
) void {
    mod.addIncludePath(b.path("src/felix/c"));
    mod.addCSourceFile(.{
        .file = b.path("src/felix/c/pocketfft_wrapper.cpp"),
        .flags = &.{ "-std=c++17", "-O3", "-fno-sanitize=undefined" },
    });
    mod.link_libc = true;
    mod.link_libcpp = true;
    if (tiff_lib_dir) |lib_dir| {
        if (lib_dir.len > 0) {
            mod.addLibraryPath(.{ .cwd_relative = lib_dir });
            if (target.result.os.tag != .windows) {
                mod.addRPath(.{ .cwd_relative = lib_dir });
            }
            mod.linkSystemLibrary("tiff", .{ .use_pkg_config = .no });
            return;
        }
    }
    mod.linkSystemLibrary("tiff", .{});
}

pub fn build(b: *std.Build) void {
    const requested_target = b.standardTargetOptions(.{});
    // Zig 0.17.1's bundled libcxxabi conflicts with MSVC 14.52's
    // vcruntime_typeinfo.h when link_libcpp is enabled. Using the
    // windows-gnu ABI still emits a standard COFF .lib import library
    // and C-ABI DLL compatible with MSVC Cython extensions.
    const target = if (requested_target.result.os.tag == .windows and
        requested_target.result.abi == .msvc)
    blk: {
        var query = requested_target.query;
        query.abi = .gnu;
        break :blk b.resolveTargetQuery(query);
    } else requested_target;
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
    const gpu_opt = b.option(
        bool,
        "gpu",
        "Enable AMD HIP GPU backend for Felix Zig targets",
    ) orelse defaults.gpu;
    const rocm_path = b.option(
        []const u8,
        "rocm-path",
        "ROCm installation directory",
    ) orelse "/opt/rocm";
    const gpu_arch = b.option(
        []const u8,
        "gpu-arch",
        "AMD GPU offload architecture",
    ) orelse "gfx1103";
    const tiff_lib_dir = b.option(
        []const u8,
        "tiff-lib-dir",
        "Directory containing libtiff (defaults to TIFF_LIB_DIR env var)",
    ) orelse b.graph.environ_map.get("TIFF_LIB_DIR");

    const cpu_opts = b.addOptions();
    cpu_opts.addOption(buildoptions.Options, "values", .{
        .simd = simd_opt,
        .simd_vector_width = simd_width_opt,
        .bspline_simd = bspline_simd_opt,
        .rg_simd_width = rg_simd_width_opt,
        .gpu = false,
    });
    const cpu_build_options_mod = cpu_opts.createModule();

    const gpu_opts = b.addOptions();
    gpu_opts.addOption(buildoptions.Options, "values", .{
        .simd = simd_opt,
        .simd_vector_width = simd_width_opt,
        .bspline_simd = bspline_simd_opt,
        .rg_simd_width = rg_simd_width_opt,
        .gpu = true,
    });
    const gpu_build_options_mod = gpu_opts.createModule();

    const lagomath_dep = b.dependency("lagomath", .{
        .target = target,
        .optimize = optimize,
    });
    const lagomath_module = lagomath_dep.module("lagomath");

    const felix_cpu_module = b.createModule(.{
        .root_source_file = b.path("src/felix/zig/felix.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "lagomath", .module = lagomath_module },
            .{ .name = "build_options", .module = cpu_build_options_mod },
        },
    });
    configureModuleLinks(b, target, tiff_lib_dir, felix_cpu_module);

    const rocm_lib = b.fmt("{s}/lib", .{rocm_path});
    const rocm_inc = b.fmt("{s}/include", .{rocm_path});
    const hipcc = b.fmt("{s}/bin/hipcc", .{rocm_path});
    const compile_hip = b.addSystemCommand(&.{
        hipcc,
        "-c",
        "-O2",
        "-std=c++17",
        "-x",
        "hip",
        "-MMD",
        "-MF",
    });
    _ = compile_hip.addDepFileOutputArg("felix_hip.d");
    compile_hip.addArgs(&.{
        b.fmt("--offload-arch={s}", .{gpu_arch}),
        b.fmt("-I{s}", .{rocm_inc}),
        "-Isrc/felix/hip",
    });
    compile_hip.addFileArg(b.path("src/felix/hip/felix_hip.hip"));
    compile_hip.addArg("-o");
    const hip_object = compile_hip.addOutputFileArg("felix_hip.o");

    const translated_hip_h = b.addTranslateC(.{
        .root_source_file = b.path("src/felix/hip/felix_hip.h"),
        .target = target,
        .optimize = optimize,
    });

    const felix_hip_module = b.createModule(.{
        .root_source_file = b.path("src/felix/hip/hip_backend.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "build_options", .module = gpu_build_options_mod },
            .{ .name = "felix_hip_c", .module = translated_hip_h.createModule() },
        },
    });
    felix_hip_module.addObjectFile(hip_object);
    felix_hip_module.addLibraryPath(.{ .cwd_relative = rocm_lib });
    felix_hip_module.addRPath(.{ .cwd_relative = rocm_lib });
    felix_hip_module.linkSystemLibrary("amdhip64", .{ .use_pkg_config = .no });
    felix_hip_module.linkSystemLibrary("hipfft", .{ .use_pkg_config = .no });
    felix_hip_module.link_libc = true;
    felix_hip_module.link_libcpp = true;

    const felix_gpu_module = b.createModule(.{
        .root_source_file = b.path("src/felix/zig/felix.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "lagomath", .module = lagomath_module },
            .{ .name = "build_options", .module = gpu_build_options_mod },
            .{ .name = "felix_hip", .module = felix_hip_module },
        },
    });
    configureModuleLinks(b, target, tiff_lib_dir, felix_gpu_module);

    const felix_module = if (gpu_opt) felix_gpu_module else felix_cpu_module;
    b.modules.put(b.allocator, b.dupe("felix"), felix_module) catch @panic("OOM");

    const abi_module = b.createModule(.{
        .root_source_file = b.path("src/felix/zig/c_felix.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .pic = true,
        .imports = &.{.{ .name = "felix", .module = felix_cpu_module }},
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

    const gpu_test_mod = b.createModule(.{
        .root_source_file = b.path("src/test_gpu.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .imports = &.{
            .{ .name = "felix", .module = felix_gpu_module },
            .{ .name = "felix_hip", .module = felix_hip_module },
            .{ .name = "lagomath", .module = lagomath_module },
        },
    });
    const gpu_test_exe = b.addTest(.{ .root_module = gpu_test_mod });
    const run_gpu_test = b.addRunArtifact(gpu_test_exe);
    b.step("test-gpu", "Run HIP GPU DIC parity test suite").dependOn(&run_gpu_test.step);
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
        .{
            .step_name = "dicperf",
            .exe_name = "run_dicperf",
            .description = "Run dicperf CPU vs GPU DIC benchmark runner",
            .source_path = "src/run_dicperf.zig",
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
