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
    def0: []const []const u8,
    def1: []const []const u8,
    calib: []const u8,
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
        "data/examples/ex09_stereo_platehole/meta.json",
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

    const paths0 = try allocator.alloc([]const u8, 1 + meta.def0.len);
    defer allocator.free(paths0);
    const paths1 = try allocator.alloc([]const u8, 1 + meta.def1.len);
    defer allocator.free(paths1);
    paths0[0] = meta.ref0;
    paths1[0] = meta.ref1;
    for (meta.def0, 0..) |pp, ii| paths0[1 + ii] = pp;
    for (meta.def1, 0..) |pp, ii| paths1[1 + ii] = pp;

    const seeds = [_]felix.SeedPoint{.{ .x = meta.seed[0], .y = meta.seed[1] }};

    const t0 = std.Io.Clock.awake.now(io);
    var dic_res = try felix.correlate3dFiles(
        allocator,
        io,
        paths0,
        paths1,
        roi.mask,
        calib,
        .{
            .subset_size = meta.subset_size,
            .subset_step = meta.subset_step,
            .max_disp = meta.max_displacement,
            .corr_crit = .znssd,
            .shape_func = .affine,
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .reliability,
            .optimizer = .icgn,
            .seeds = &seeds,
            .num_threads = try demo.demoThreads(init, 4),
        },
    );
    defer felix.deinitDicResults(allocator, &dic_res);
    const t1 = std.Io.Clock.awake.now(io);

    var strain_res = try felix.calculateStrain3dFromDic(
        allocator,
        io,
        &dic_res,
        .{
            .window_size = 5,
            .poly_order = .q9,
            .form = .almansi,
            .partial_window = 1.0,
            .save = .{
                .output_results = true,
                .basepath = "out/ex09_stereo_platehole",
            },
            .num_threads = try demo.demoThreads(init, 4),
        },
        &.{},
    );
    defer felix.deinitStrainResults(allocator, &strain_res);
    const t2 = std.Io.Clock.awake.now(io);
    try demo.writeStereoCsv(allocator, io, "out/ex09_stereo_platehole", &dic_res);

    const dic_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
    const strain_ms = @as(f64, @floatFromInt(t1.durationTo(t2).nanoseconds)) / 1e6;

    std.debug.print(
        "ex09_stereo_platehole: {d} frames, {d} subsets | " ++
            "stereo DIC: {d:.2} ms | 3D strain: {d:.2} ms\n",
        .{ dic_res.num_frames, dic_res.num_ss, dic_ms, strain_ms },
    );
}
