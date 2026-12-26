// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const felix = @import("felix");

const Ex09Meta = struct {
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

fn parseUsizeArg(val: []const u8) !usize {
    return std.fmt.parseInt(usize, val, 10);
}

fn medianF64(allocator: std.mem.Allocator, vals: []const f64) !f64 {
    const sorted = try allocator.dupe(f64, vals);
    defer allocator.free(sorted);
    std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
    const mid = sorted.len / 2;
    if (sorted.len % 2 == 1) {
        return sorted[mid];
    }
    return 0.5 * (sorted[mid - 1] + sorted[mid]);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var runs: usize = 3;
    var threads: usize = 1;
    var opt_kind: felix.OptimizerKind = .icgn;

    var args = try init.minimal.args.iterateAllocator(allocator);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--runs")) {
            if (args.next()) |v| runs = try parseUsizeArg(v);
        } else if (std.mem.eql(u8, arg, "--threads") or
            std.mem.eql(u8, arg, "--total-threads"))
        {
            if (args.next()) |v| threads = try parseUsizeArg(v);
        } else if (std.mem.eql(u8, arg, "--optimizer")) {
            if (args.next()) |v| {
                if (std.mem.eql(u8, v, "falm") or std.mem.eql(u8, v, "FALM")) {
                    opt_kind = .falm;
                } else {
                    opt_kind = .icgn;
                }
            }
        }
    }

    const meta_bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "data/examples/ex09_stereo_platehole/meta.json",
        allocator,
        .limited(1024 * 1024),
    );
    defer allocator.free(meta_bytes);

    const parsed = try std.json.parseFromSlice(Ex09Meta, allocator, meta_bytes, .{});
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

    var imgs0 = try allocator.alloc(felix.Image, paths0.len);
    defer {
        for (imgs0) |*im| felix.deinitImage(allocator, im);
        allocator.free(imgs0);
    }
    var imgs1 = try allocator.alloc(felix.Image, paths1.len);
    defer {
        for (imgs1) |*im| felix.deinitImage(allocator, im);
        allocator.free(imgs1);
    }
    for (paths0, 0..) |pp, ii| {
        imgs0[ii] = try felix.readTiff(allocator, pp);
    }
    for (paths1, 0..) |pp, ii| {
        imgs1[ii] = try felix.readTiff(allocator, pp);
    }

    const seeds = [_]felix.SeedPoint{.{ .x = meta.seed[0], .y = meta.seed[1] }};
    const conf = felix.Config{
        .subset_size = meta.subset_size,
        .subset_step = meta.subset_step,
        .max_disp = meta.max_displacement,
        .corr_crit = .znssd,
        .shape_func = .affine,
        .seed_strategy = .fft_multi_win,
        .corr_strategy = .reliability,
        .optimizer = opt_kind,
        .seeds = &seeds,
        .num_threads = threads,
    };

    var run_ms = try allocator.alloc(f64, runs);
    defer allocator.free(run_ms);
    var num_frames: usize = 0;
    var num_ss: usize = 0;

    for (0..runs) |rr| {
        const t0 = std.Io.Clock.awake.now(io);
        var res = try felix.correlate3dImages(
            allocator,
            io,
            imgs0,
            imgs1,
            roi.mask,
            calib,
            conf,
        );
        const t1 = std.Io.Clock.awake.now(io);
        num_frames = res.num_frames;
        num_ss = res.num_ss;
        felix.deinitDicResults(allocator, &res);
        run_ms[rr] = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;
    }

    const med_ms = try medianF64(allocator, run_ms);
    var min_ms: f64 = run_ms[0];
    var max_ms: f64 = run_ms[0];
    for (run_ms) |vv| {
        if (vv < min_ms) min_ms = vv;
        if (vv > max_ms) max_ms = vv;
    }

    var out_buf: [2048]u8 = undefined;
    var out_writer = std.Io.File.stdout().writer(io, &out_buf);
    const out = &out_writer.interface;
    try out.print(
        "{{\"benchmark\":\"ex09_stereo_platehole\",\"threads\":{d}," ++
            "\"runs\":{d},\"num_frames\":{d},\"num_subsets\":{d}," ++
            "\"median_ms\":{d:.4},\"min_ms\":{d:.4},\"max_ms\":{d:.4}}}\n",
        .{ threads, runs, num_frames, num_ss, med_ms, min_ms, max_ms },
    );
    try out.flush();
}
