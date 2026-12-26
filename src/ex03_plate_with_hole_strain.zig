// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const felix = @import("felix");
const demo = @import("demo_helpers.zig");

const Meta = struct {
    width: usize,
    height: usize,
    ref: []const u8,
    def: []const []const u8,
    roi_mask: []const u8,
    seed: []const i32,
    subset_size: i32,
    subset_step: i32,
    max_displacement: i32,
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const meta_bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "data/examples/ex02_plate_with_hole/meta.json",
        allocator,
        .limited(1024 * 1024),
    );
    defer allocator.free(meta_bytes);

    const parsed = try std.json.parseFromSlice(Meta, allocator, meta_bytes, .{});
    defer parsed.deinit();
    const meta = parsed.value;

    var roi = try felix.loadRawRoiMask(
        allocator,
        io,
        meta.roi_mask,
        meta.width,
        meta.height,
    );
    defer felix.deinitRoiMask(allocator, &roi);

    const paths = try allocator.alloc([]const u8, 1 + meta.def.len);
    defer allocator.free(paths);
    paths[0] = meta.ref;
    for (meta.def, 0..) |def_path, ii| {
        paths[1 + ii] = def_path;
    }

    const num_seeds = meta.seed.len / 2;
    const seeds = try allocator.alloc(felix.SeedPoint, num_seeds);
    defer allocator.free(seeds);
    for (0..num_seeds) |ii| {
        seeds[ii] = .{ .x = meta.seed[2 * ii], .y = meta.seed[2 * ii + 1] };
    }

    const threads = try demo.demoThreads(init, 0);
    var dic_res = try felix.correlate2dFiles(allocator, io, paths, roi.mask, .{
        .subset_size = meta.subset_size,
        .subset_step = meta.subset_step,
        .shape_func = .affine,
        .max_disp = meta.max_displacement,
        .corr_crit = .znssd,
        .seed_strategy = .fft_multi_win,
        .corr_strategy = .reliability,
        .num_threads = threads,
        .seeds = seeds,
    });
    defer felix.deinitDicResults(allocator, &dic_res);

    var strain_res = try felix.calculateStrain2dFromDic(
        allocator,
        io,
        &dic_res,
        .{
            .window_size = 5,
            .poly_order = .q4,
            .form = .almansi,
            .partial_window = 1.0,
            .num_threads = threads,
            .save = .{
                .output_results = true,
                .basepath = "out/ex03_plate_with_hole_strain",
                .prefix = "strain_dic_results_",
                .delimiter = ",",
            },
        },
        &.{},
    );
    defer felix.deinitStrainResults(allocator, &strain_res);

    var valid_last: usize = 0;
    const last_off = (strain_res.num_frames - 1) * strain_res.nwindows;
    for (0..strain_res.nwindows) |ii| {
        if (strain_res.valid_window[last_off + ii] != 0) {
            valid_last += 1;
        }
    }

    std.debug.print(
        "ex03_plate_with_hole_strain: frames={d}, grid={d}x{d}, valid_last={d}\n",
        .{ strain_res.num_frames, strain_res.nss_x, strain_res.nss_y, valid_last },
    );
}
