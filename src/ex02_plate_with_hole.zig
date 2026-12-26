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

    const conf = felix.Config{
        .subset_size = meta.subset_size,
        .subset_step = meta.subset_step,
        .shape_func = .affine,
        .max_disp = meta.max_displacement,
        .corr_crit = .znssd,
        .seed_strategy = .fft_multi_win,
        .corr_strategy = .reliability,
        .num_threads = try demo.demoThreads(init, 0),
        .seeds = seeds,
        .save = .{
            .output_results = true,
            .basepath = "out/ex02_plate_with_hole",
            .prefix = "dic_results_",
            .delimiter = ",",
        },
    };

    var res = try felix.correlate2dFiles(allocator, io, paths, roi.mask, conf);
    defer felix.deinitDicResults(allocator, &res);

    std.debug.print(
        "ex02_plate_with_hole: frames={d}, subsets={d}\n",
        .{ res.num_frames, res.num_ss },
    );
}
