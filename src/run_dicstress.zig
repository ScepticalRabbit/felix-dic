// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const felix = @import("felix");

fn runCase(
    allocator: std.mem.Allocator,
    io: std.Io,
    label: []const u8,
    ref_path: []const u8,
    def_path: []const u8,
    roi_mask: []const bool,
    seeds: []const felix.SeedPoint,
    corr_strategy: felix.CorrStrategy,
    threads: usize,
    save_root: ?[]const u8,
) !void {
    const paths = [_][]const u8{ ref_path, def_path };
    const strat_name = @tagName(corr_strategy);
    var save_conf = felix.SaveConfig{};
    var save_dir_buf: [512]u8 = undefined;
    if (save_root) |root_dir| {
        const sub = try std.fmt.bufPrint(
            &save_dir_buf,
            "{s}/{s}_{s}",
            .{ root_dir, label, strat_name },
        );
        try std.Io.Dir.cwd().createDirPath(io, sub);
        save_conf = .{
            .output_results = true,
            .basepath = sub,
            .prefix = "dic_results_",
        };
    }

    const t0 = std.Io.Clock.awake.now(io);
    var res = felix.correlate2dFiles(allocator, io, &paths, roi_mask, .{
        .subset_size = 31,
        .subset_step = 15,
        .max_disp = 600,
        .corr_crit = .znssd,
        .shape_func = .affine,
        .optimizer = .icgn,
        .seed_strategy = .fft_multi_win,
        .corr_strategy = corr_strategy,
        .threshold = 0.9,
        .num_threads = threads,
        .seeds = seeds,
        .save = save_conf,
    }) catch |err| {
        std.debug.print(
            "{s:<34} | {s:<11} | ERROR: {s}\n",
            .{ label, @tagName(corr_strategy), @errorName(err) },
        );
        return;
    };
    defer felix.deinitDicResults(allocator, &res);
    const t1 = std.Io.Clock.awake.now(io);
    const ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

    var valid: usize = 0;
    var below_90: usize = 0;
    var below_95: usize = 0;
    var min_cost: f64 = std.math.inf(f64);
    var sum_cost: f64 = 0.0;
    for (0..res.num_ss) |ss| {
        const c = res.cost[ss];
        if (!std.math.isNan(c) and !std.math.isNan(res.u[ss])) {
            valid += 1;
            sum_cost += c;
            if (c < min_cost) min_cost = c;
            if (c < 0.90) below_90 += 1;
            if (c < 0.95) below_95 += 1;
        }
    }
    const lost = res.num_ss - valid;
    const mean_cost = if (valid > 0) sum_cost / @as(f64, @floatFromInt(valid)) else 0.0;
    std.debug.print(
        "{s:<34} | {s:<11} | valid={d:>5}/{d:<5} (lost={d:>4}) | " ++
            "min_c={d:.4} mean_c={d:.4} <0.95:{d:>4} <0.90:{d:>4} | {d:>7.1} ms\n",
        .{
            label,
            strat_name,
            valid,
            res.num_ss,
            lost,
            min_cost,
            mean_cost,
            below_95,
            below_90,
            ms,
        },
    );
}

fn writeStereoCsv(
    allocator: std.mem.Allocator,
    io: std.Io,
    save_dir: []const u8,
    res: *const felix.DicResults,
) !void {
    try std.Io.Dir.cwd().createDirPath(io, save_dir);
    var path_buf: [512]u8 = undefined;
    const csv_path = try std.fmt.bufPrint(
        &path_buf,
        "{s}/dic_results_frame1.csv",
        .{save_dir},
    );
    var file = try std.Io.Dir.cwd().createFile(io, csv_path, .{});
    defer file.close(io);

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    try out.appendSlice(
        allocator,
        "subset_x,subset_y,x_mm,y_mm,z_mm,u_mm,v_mm,w_mm," ++
            "converged,cost_zncc,stereo_converged,stereo_cost\n",
    );

    const frame_off = res.num_ss;
    const x_mm = res.x_mm.?;
    const y_mm = res.y_mm.?;
    const z_mm = res.z_mm.?;
    const u_mm = res.u_mm.?;
    const v_mm = res.v_mm.?;
    const w_mm = res.w_mm.?;
    const st_conv = res.stereo_converged.?;
    const st_cost = res.stereo_cost.?;

    var line_buf: [512]u8 = undefined;
    for (0..res.num_ss) |ss| {
        const idx = frame_off + ss;
        const line = try std.fmt.bufPrint(
            &line_buf,
            "{d},{d},{d:.8},{d:.8},{d:.8},{d:.8},{d:.8},{d:.8}," ++
                "{d},{d:.8},{d},{d:.8}\n",
            .{
                res.ss_x[ss],
                res.ss_y[ss],
                x_mm[idx],
                y_mm[idx],
                z_mm[idx],
                u_mm[idx],
                v_mm[idx],
                w_mm[idx],
                res.converged[idx],
                res.cost[idx],
                st_conv[idx],
                st_cost[idx],
            },
        );
        try out.appendSlice(allocator, line);
    }
    try file.writePositionalAll(io, out.items, 0);
}

fn runCaseStereo(
    allocator: std.mem.Allocator,
    io: std.Io,
    label: []const u8,
    ref0: []const u8,
    def0: []const u8,
    ref1: []const u8,
    def1: []const u8,
    roi_mask: []const bool,
    calib: felix.Calib,
    seeds: []const felix.SeedPoint,
    corr_strategy: felix.CorrStrategy,
    stereo_seed_strategy: felix.StereoSeedStrategy,
    threads: usize,
    save_root: ?[]const u8,
) !void {
    const paths0 = [_][]const u8{ ref0, def0 };
    const paths1 = [_][]const u8{ ref1, def1 };
    const strat_name = @tagName(corr_strategy);
    const seed_name = @tagName(stereo_seed_strategy);

    const t0 = std.Io.Clock.awake.now(io);
    var res = felix.correlate3dFiles(
        allocator,
        io,
        &paths0,
        &paths1,
        roi_mask,
        calib,
        .{
            .subset_size = 31,
            .subset_step = 15,
            .max_disp = 600,
            .corr_crit = .znssd,
            .shape_func = .affine,
            .optimizer = .icgn,
            .seed_strategy = .fft_multi_win,
            .stereo_seed_strategy = stereo_seed_strategy,
            .corr_strategy = corr_strategy,
            .threshold = 0.9,
            .num_threads = threads,
            .seeds = seeds,
        },
    ) catch |err| {
        std.debug.print(
            "{s:<41} | {s:<16} | {s:<29} | ERROR: {s}\n",
            .{ label, strat_name, seed_name, @errorName(err) },
        );
        return;
    };
    defer felix.deinitDicResults(allocator, &res);
    const t1 = std.Io.Clock.awake.now(io);
    const ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

    if (save_root) |root_dir| {
        var save_dir_buf: [512]u8 = undefined;
        const sub = try std.fmt.bufPrint(
            &save_dir_buf,
            "{s}/{s}_{s}_{s}",
            .{ root_dir, label, strat_name, seed_name },
        );
        try writeStereoCsv(allocator, io, sub, &res);
    }

    const frame_off = res.num_ss;
    const u_mm = res.u_mm.?;
    const v_mm = res.v_mm.?;
    const w_mm = res.w_mm.?;
    var valid: usize = 0;
    var sum_cost: f64 = 0.0;
    var min_cost: f64 = std.math.inf(f64);
    for (0..res.num_ss) |ss| {
        const idx = frame_off + ss;
        const c = res.cost[idx];
        if (!std.math.isNan(u_mm[idx]) and
            !std.math.isNan(v_mm[idx]) and
            !std.math.isNan(w_mm[idx]))
        {
            valid += 1;
            if (!std.math.isNan(c)) {
                sum_cost += c;
                if (c < min_cost) min_cost = c;
            }
        }
    }
    const lost = res.num_ss - valid;
    const mean_cost = if (valid > 0) sum_cost / @as(f64, @floatFromInt(valid)) else 0.0;
    std.debug.print(
        "{s:<41} | {s:<16} | {s:<29} | valid={d:>5}/{d:<5} (lost={d:>4}) | " ++
            "min_c={d:.4} mean_c={d:.4} | {d:>7.1} ms\n",
        .{
            label,
            strat_name,
            seed_name,
            valid,
            res.num_ss,
            lost,
            min_cost,
            mean_cost,
            ms,
        },
    );
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var save_dir: ?[]const u8 = null;
    var all_solvers = false;
    var stereo_mode = false;
    var stereo_slice_a = false;
    var stereo_slice_b = false;
    var args = try init.minimal.args.iterateAllocator(allocator);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--save-dir")) {
            if (args.next()) |v| save_dir = v;
        } else if (std.mem.eql(u8, arg, "--all-solvers")) {
            all_solvers = true;
        } else if (std.mem.eql(u8, arg, "--stereo")) {
            stereo_mode = true;
        } else if (std.mem.eql(u8, arg, "--stereo-slice-a")) {
            stereo_mode = true;
            stereo_slice_a = true;
        } else if (std.mem.eql(u8, arg, "--stereo-slice-b")) {
            stereo_mode = true;
            stereo_slice_b = true;
        }
    }

    const threads: usize = 6;

    if (stereo_mode) {
        const calib = try felix.loadCalibFile(
            allocator,
            io,
            "dicstress/out/calib_stereo.txt",
            ',',
        );
        var roi = try felix.loadRawRoiMask(
            allocator,
            io,
            "dicstress/out/roi_mask_3d.bin",
            2464,
            2056,
        );
        defer felix.deinitRoiMask(allocator, &roi);

        const seeds = [_]felix.SeedPoint{.{ .x = 1231, .y = 1995 }};
        const stereo_cases = [_]struct {
            label: []const u8,
            ref0: []const u8,
            def0: []const u8,
            ref1: []const u8,
            def1: []const u8,
        }{
            .{
                .label = "tension_stressmed_grad_stereo_noise",
                .ref0 = "dicstress/out/tension_stressmed_perlin_grad_stereo_noise/" ++
                    "tension_stressmed_perlin_grad_stereo_noise_cam0_frame0.tiff",
                .def0 = "dicstress/out/tension_stressmed_perlin_grad_stereo_noise/" ++
                    "tension_stressmed_perlin_grad_stereo_noise_cam0_frame1.tiff",
                .ref1 = "dicstress/out/tension_stressmed_perlin_grad_stereo_noise/" ++
                    "tension_stressmed_perlin_grad_stereo_noise_cam1_frame0.tiff",
                .def1 = "dicstress/out/tension_stressmed_perlin_grad_stereo_noise/" ++
                    "tension_stressmed_perlin_grad_stereo_noise_cam1_frame1.tiff",
            },
            .{
                .label = "tension_shear_stressmed_grad_stereo_noise",
                .ref0 = "dicstress/out/tension_shear_stressmed_perlin_grad_stereo_noise/" ++
                    "tension_shear_stressmed_perlin_grad_stereo_noise_cam0_frame0.tiff",
                .def0 = "dicstress/out/tension_shear_stressmed_perlin_grad_stereo_noise/" ++
                    "tension_shear_stressmed_perlin_grad_stereo_noise_cam0_frame1.tiff",
                .ref1 = "dicstress/out/tension_shear_stressmed_perlin_grad_stereo_noise/" ++
                    "tension_shear_stressmed_perlin_grad_stereo_noise_cam1_frame0.tiff",
                .def1 = "dicstress/out/tension_shear_stressmed_perlin_grad_stereo_noise/" ++
                    "tension_shear_stressmed_perlin_grad_stereo_noise_cam1_frame1.tiff",
            },
        };

        const strats_all = [_]felix.CorrStrategy{
            .raster,
            .raster_simd,
            .raster_repair,
            .rast_rel_simd,
            .reliability,
            .reliability_simd,
        };
        const strats_core = [_]felix.CorrStrategy{
            .raster_repair,
            .rast_rel_simd,
            .reliability,
            .reliability_simd,
        };
        const strats: []const felix.CorrStrategy = if (all_solvers)
            &strats_all
        else
            &strats_core;

        if (stereo_slice_a) {
            const tc = stereo_cases[1];
            const stereo_seeds = [_]felix.StereoSeedStrategy{
                .epipolar_fft,
                .epipolar_then_prev_frame,
                .fft_multi_win,
                .fft_multi_win_then_prev_frame,
            };
            for (stereo_seeds) |ss_strat| {
                try runCaseStereo(
                    allocator,
                    io,
                    tc.label,
                    tc.ref0,
                    tc.def0,
                    tc.ref1,
                    tc.def1,
                    roi.mask,
                    calib,
                    &seeds,
                    .reliability_simd,
                    ss_strat,
                    threads,
                    save_dir,
                );
            }
            return;
        }

        if (stereo_slice_b) {
            const tc = stereo_cases[1];
            const stereo_seeds = [_]felix.StereoSeedStrategy{
                .epipolar_fft,
                .epipolar_then_prev_frame,
            };
            for (stereo_seeds) |ss_strat| {
                for (strats_all) |st| {
                    try runCaseStereo(
                        allocator,
                        io,
                        tc.label,
                        tc.ref0,
                        tc.def0,
                        tc.ref1,
                        tc.def1,
                        roi.mask,
                        calib,
                        &seeds,
                        st,
                        ss_strat,
                        threads,
                        save_dir,
                    );
                }
            }
            return;
        }

        for (stereo_cases) |tc| {
            for (strats) |st| {
                try runCaseStereo(
                    allocator,
                    io,
                    tc.label,
                    tc.ref0,
                    tc.def0,
                    tc.ref1,
                    tc.def1,
                    roi.mask,
                    calib,
                    &seeds,
                    st,
                    .epipolar_then_prev_frame,
                    threads,
                    save_dir,
                );
            }
        }
        return;
    }

    var roi = try felix.loadRawRoiMask(
        allocator,
        io,
        "dicstress/out/roi_mask.bin",
        2464,
        2056,
    );
    defer felix.deinitRoiMask(allocator, &roi);

    const seeds = [_]felix.SeedPoint{.{ .x = 1995, .y = 1950 }};

    const cases = [_]struct { label: []const u8, ref: []const u8, def: []const u8 }{
        .{
            .label = "tension_stressmed_grad_noise",
            .ref = "dicstress/out/tension_stressmed_perlin_grad_2d_noise/" ++
                "tension_stressmed_perlin_grad_2d_noise_cam0_frame0.tiff",
            .def = "dicstress/out/tension_stressmed_perlin_grad_2d_noise/" ++
                "tension_stressmed_perlin_grad_2d_noise_cam0_frame1.tiff",
        },
        .{
            .label = "tension_shear_stressmed_grad_noise",
            .ref = "dicstress/out/tension_shear_stressmed_perlin_grad_2d_noise/" ++
                "tension_shear_stressmed_perlin_grad_2d_noise_cam0_frame0.tiff",
            .def = "dicstress/out/tension_shear_stressmed_perlin_grad_2d_noise/" ++
                "tension_shear_stressmed_perlin_grad_2d_noise_cam0_frame1.tiff",
        },
        .{
            .label = "tension_stresshigh_grad_noise",
            .ref = "dicstress/out/tension_stresshigh_perlin_grad_2d_noise/" ++
                "tension_stresshigh_perlin_grad_2d_noise_cam0_frame0.tiff",
            .def = "dicstress/out/tension_stresshigh_perlin_grad_2d_noise/" ++
                "tension_stresshigh_perlin_grad_2d_noise_cam0_frame1.tiff",
        },
        .{
            .label = "tension_shear_stresshigh_grad_noise",
            .ref = "dicstress/out/tension_shear_stresshigh_perlin_grad_2d_noise/" ++
                "tension_shear_stresshigh_perlin_grad_2d_noise_cam0_frame0.tiff",
            .def = "dicstress/out/tension_shear_stresshigh_perlin_grad_2d_noise/" ++
                "tension_shear_stresshigh_perlin_grad_2d_noise_cam0_frame1.tiff",
        },
    };

    for (cases) |tc| {
        if (all_solvers) {
            try runCase(
                allocator,
                io,
                tc.label,
                tc.ref,
                tc.def,
                roi.mask,
                &seeds,
                .raster,
                threads,
                save_dir,
            );
            try runCase(
                allocator,
                io,
                tc.label,
                tc.ref,
                tc.def,
                roi.mask,
                &seeds,
                .raster_simd,
                threads,
                save_dir,
            );
        }
        try runCase(
            allocator,
            io,
            tc.label,
            tc.ref,
            tc.def,
            roi.mask,
            &seeds,
            .raster_repair,
            threads,
            save_dir,
        );
        try runCase(
            allocator,
            io,
            tc.label,
            tc.ref,
            tc.def,
            roi.mask,
            &seeds,
            .rast_rel_simd,
            threads,
            save_dir,
        );
        try runCase(
            allocator,
            io,
            tc.label,
            tc.ref,
            tc.def,
            roi.mask,
            &seeds,
            .reliability,
            threads,
            save_dir,
        );
        try runCase(
            allocator,
            io,
            tc.label,
            tc.ref,
            tc.def,
            roi.mask,
            &seeds,
            .reliability_simd,
            threads,
            save_dir,
        );
    }
}
