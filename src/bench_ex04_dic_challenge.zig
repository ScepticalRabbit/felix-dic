// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const felix = @import("felix");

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

    var runs: usize = 5;
    var threads: usize = 1;
    var out_dir: ?[]const u8 = null;
    var corr_strategy: felix.CorrStrategy = .reliability;
    var seed_strategy: felix.SeedStrategy = .fft_multi_win;
    var precision_mode: felix.PrecisionMode = .hybrid_fft_f32;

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
        } else if (std.mem.eql(u8, arg, "--out-dir")) {
            if (args.next()) |v| out_dir = v;
        } else if (std.mem.eql(u8, arg, "--corr-strategy")) {
            if (args.next()) |v| {
                corr_strategy = std.meta.stringToEnum(felix.CorrStrategy, v) orelse
                    return error.InvalidCorrStrategy;
            }
        } else if (std.mem.eql(u8, arg, "--seed-strategy")) {
            if (args.next()) |v| {
                if (std.mem.eql(u8, v, "fft_single_win")) {
                    seed_strategy = .fft_single_win;
                } else {
                    seed_strategy = .fft_multi_win;
                }
            }
        } else if (std.mem.eql(u8, arg, "--precision-mode")) {
            if (args.next()) |v| {
                precision_mode = std.meta.stringToEnum(felix.PrecisionMode, v) orelse
                    return error.InvalidPrecisionMode;
            }
        }
    }

    const meta_bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "data/examples/ex04_dic_challenge/meta.json",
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
    const seeds = [_]felix.SeedPoint{.{ .x = meta.seed[0], .y = meta.seed[1] }};

    const conf = felix.Config{
        .subset_size = meta.subset_size,
        .subset_step = meta.subset_step,
        .max_disp = meta.max_displacement,
        .corr_crit = .znssd,
        .shape_func = .affine,
        .optimizer = .icgn,
        .seed_strategy = seed_strategy,
        .corr_strategy = corr_strategy,
        .precision_mode = precision_mode,
        .num_threads = threads,
        .seeds = &seeds,
    };

    // Warmup run
    {
        var warm = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, conf);
        felix.deinitDicResults(allocator, &warm);
    }

    const times_ms = try allocator.alloc(f64, runs);
    defer allocator.free(times_ms);
    var num_subsets: usize = 0;

    for (0..runs) |rr| {
        const t0 = std.Io.Clock.awake.now(io);
        var res = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, conf);
        const t1 = std.Io.Clock.awake.now(io);
        num_subsets = res.num_ss;
        felix.deinitDicResults(allocator, &res);

        const elapsed_ns = t0.durationTo(t1).nanoseconds;
        times_ms[rr] = @as(f64, @floatFromInt(elapsed_ns)) / 1.0e6;
    }

    const med_ms = try medianF64(allocator, times_ms);
    var sum_ms: f64 = 0.0;
    var min_ms: f64 = times_ms[0];
    var max_ms: f64 = times_ms[0];
    for (times_ms) |tm| {
        sum_ms += tm;
        min_ms = @min(min_ms, tm);
        max_ms = @max(max_ms, tm);
    }
    const mean_ms = sum_ms / @as(f64, @floatFromInt(runs));
    const throughput = @as(f64, @floatFromInt(num_subsets)) / (med_ms / 1000.0);

    const summary = try std.fmt.allocPrint(
        allocator,
        "{{\"benchmark\":\"ex04_dic_challenge\",\"threads\":{d},\"runs\":{d}," ++
            "\"subsets\":{d},\"median_ms\":{d:.3},\"mean_ms\":{d:.3}," ++
            "\"min_ms\":{d:.3},\"max_ms\":{d:.3},\"subsets_per_s\":{d:.1}}}\n",
        .{ threads, runs, num_subsets, med_ms, mean_ms, min_ms, max_ms, throughput },
    );
    defer allocator.free(summary);

    std.debug.print("{s}", .{summary});

    if (out_dir) |dir_path| {
        try std.Io.Dir.cwd().createDirPath(io, dir_path);
        const json_path = try std.fmt.allocPrint(allocator, "{s}/summary.json", .{dir_path});
        defer allocator.free(json_path);
        const file = try std.Io.Dir.cwd().createFile(io, json_path, .{});
        defer file.close(io);
        try file.writePositionalAll(io, summary, 0);
    }
}
