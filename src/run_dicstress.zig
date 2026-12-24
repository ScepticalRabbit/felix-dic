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
    defer res.deinit(allocator);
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

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var save_dir: ?[]const u8 = null;
    var all_solvers = false;
    var args = try init.minimal.args.iterateAllocator(allocator);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--save-dir")) {
            if (args.next()) |v| save_dir = v;
        } else if (std.mem.eql(u8, arg, "--all-solvers")) {
            all_solvers = true;
        }
    }

    var roi = try felix.RoiMask.loadRawBytes(
        allocator,
        io,
        "dicstress/out/roi_mask.bin",
        2464,
        2056,
    );
    defer roi.deinit(allocator);

    const seeds = [_]felix.SeedPoint{.{ .x = 1995, .y = 1950 }};
    const threads: usize = 6;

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
