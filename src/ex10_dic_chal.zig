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
    ref0: []const u8,
    ref1: []const u8,
    calib: []const u8,
    roi_mask: []const u8,
    seed: []const i32,
    subset_size: i32,
    subset_step: i32,
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const meta_bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "data/examples/ex10_dic_chal/meta.json",
        allocator,
        .limited(1024 * 1024),
    );
    defer allocator.free(meta_bytes);

    const parsed = try std.json.parseFromSlice(Meta, allocator, meta_bytes, .{});
    defer parsed.deinit();
    const meta = parsed.value;

    const calib = try felix.loadCalibFile(allocator, io, meta.calib, ',');
    var roi = try felix.loadRawRoiMask(
        allocator,
        io,
        meta.roi_mask,
        meta.width,
        meta.height,
    );
    defer felix.deinitRoiMask(allocator, &roi);

    const num_seeds = meta.seed.len / 2;
    const seeds = try allocator.alloc(felix.SeedPoint, num_seeds);
    defer allocator.free(seeds);
    for (0..num_seeds) |ii| {
        seeds[ii] = .{ .x = meta.seed[2 * ii], .y = meta.seed[2 * ii + 1] };
    }

    const paths0 = [_][]const u8{ meta.ref0, meta.ref0 };
    const paths1 = [_][]const u8{ meta.ref1, meta.ref1 };

    const t0 = std.Io.Clock.awake.now(io);
    var res = try felix.correlate3dFiles(
        allocator,
        io,
        &paths0,
        &paths1,
        roi.mask,
        calib,
        .{
            .subset_size = meta.subset_size,
            .subset_step = meta.subset_step,
            .corr_crit = .znssd,
            .shape_func = .affine,
            .seed_strategy = .fft_single_win,
            .corr_strategy = .reliability,
            .optimizer = .icgn,
            .seeds = seeds,
            .num_threads = try demo.demoThreads(init, 8),
        },
    );
    defer felix.deinitDicResults(allocator, &res);
    const t1 = std.Io.Clock.awake.now(io);
    try demo.writeStereoCsv(allocator, io, "out/ex10_dic_chal", &res);

    const ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
    const z_mm = res.z_mm.?;
    var valid_count: usize = 0;
    var z_min: f64 = std.math.inf(f64);
    var z_max: f64 = -std.math.inf(f64);
    for (0..res.num_ss) |ss| {
        const zv = z_mm[ss];
        if (!std.math.isNan(zv)) {
            valid_count += 1;
            z_min = @min(z_min, zv);
            z_max = @max(z_max, zv);
        }
    }

    std.debug.print(
        "ex10_dic_chal: {d}/{d} valid subsets | z_mm=[{d:.2}, {d:.2}] | {d:.2} ms\n",
        .{ valid_count, res.num_ss, z_min, z_max, ms },
    );
}
