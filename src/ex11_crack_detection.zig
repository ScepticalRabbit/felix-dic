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
    threshold: f64,
    max_displacement: i32,
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const meta_bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "data/examples/ex11_crack_detection/meta.json",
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

    const paths = [_][]const u8{ meta.ref, meta.def[0] };
    const num_seeds = meta.seed.len / 2;
    const seeds = try allocator.alloc(felix.SeedPoint, num_seeds);
    defer allocator.free(seeds);
    for (0..num_seeds) |ii| {
        seeds[ii] = .{ .x = meta.seed[2 * ii], .y = meta.seed[2 * ii + 1] };
    }

    // Note: Gray-level residual (GLR) output is deferred; see log/dic2d_toport.md.
    const conf = felix.Config{
        .subset_size = meta.subset_size,
        .subset_step = meta.subset_step,
        .threshold = meta.threshold,
        .max_disp = meta.max_displacement,
        .corr_crit = .znssd,
        .shape_func = .affine,
        .seed_strategy = .fft_multi_win,
        .corr_strategy = .reliability,
        .num_threads = try demo.demoThreads(init, 0),
        .seeds = seeds,
        .save = .{
            .output_results = true,
            .basepath = "out/ex11_crack_detection",
            .prefix = "dic_results_",
            .delimiter = ",",
        },
    };

    var res = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, conf);
    defer felix.deinitDicResults(allocator, &res);

    var valid_count: usize = 0;
    for (0..res.num_ss) |ii| {
        if (std.math.isFinite(res.u[ii])) {
            valid_count += 1;
        }
    }

    std.debug.print(
        "ex11_crack_detection: subsets={d}, valid={d}\n",
        .{ res.num_ss, valid_count },
    );
}
