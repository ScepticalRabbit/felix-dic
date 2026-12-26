// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const calib_mod = @import("calib.zig");
const config = @import("config.zig");
const image_mod = @import("image.zig");
const interp_mod = @import("interp.zig");
const multiwindow_mod = @import("multiwindow.zig");
const parachunkexec = @import("parachunkexec.zig");
const reliability_simd = @import("reliability_simd.zig");
const results_mod = @import("results.zig");
const roi_update = @import("roi_update.zig");
const scalingpolicy = @import("scalingpolicy.zig");
const scans = @import("scans.zig");
const stereo_mod = @import("stereo.zig");
const subset_mod = @import("subset.zig");

pub fn correlate2dImages(
    allocator: std.mem.Allocator,
    io: std.Io,
    images: []const image_mod.Image,
    roi_mask: []const bool,
    conf: config.Config,
) !results_mod.DicResults {
    if (images.len < 2) {
        return error.ImageDimensionMismatch;
    }
    const width = images[0].width;
    const height = images[0].height;
    for (images[1..]) |img| {
        if (img.width != width or img.height != height) {
            return error.ImageDimensionMismatch;
        }
    }
    return correlate2dCore(
        allocator,
        io,
        .{ .in_memory = images },
        width,
        height,
        roi_mask,
        conf,
    );
}

pub fn correlate2dFiles(
    allocator: std.mem.Allocator,
    io: std.Io,
    paths: []const []const u8,
    roi_mask: []const bool,
    conf: config.Config,
) !results_mod.DicResults {
    if (paths.len < 2) {
        return error.ImageDimensionMismatch;
    }
    var ref_img = try image_mod.readTiff(allocator, paths[0]);
    const width = ref_img.width;
    const height = ref_img.height;
    image_mod.deinitImage(allocator, &ref_img);
    return correlate2dCore(
        allocator,
        io,
        .{ .file_paths = paths },
        width,
        height,
        roi_mask,
        conf,
    );
}

/// Runs 3D stereo DIC on in-memory images.
/// `images_cam0` and `images_cam1` each contain `[ref, def_0, def_1, ...]`.
pub fn correlate3dImages(
    allocator: std.mem.Allocator,
    io: std.Io,
    images_cam0: []const image_mod.Image,
    images_cam1: []const image_mod.Image,
    roi_mask: []const bool,
    calib: calib_mod.Calib,
    conf: config.Config,
) !results_mod.DicResults {
    if (images_cam0.len < 2 or images_cam0.len != images_cam1.len) {
        return error.ImageDimensionMismatch;
    }
    const width = images_cam0[0].width;
    const height = images_cam0[0].height;
    for (images_cam0) |img| {
        if (img.width != width or img.height != height) {
            return error.ImageDimensionMismatch;
        }
    }
    for (images_cam1) |img| {
        if (img.width != width or img.height != height) {
            return error.ImageDimensionMismatch;
        }
    }
    return correlate3dCore(
        allocator,
        io,
        .{ .in_memory = images_cam0 },
        .{ .in_memory = images_cam1 },
        width,
        height,
        roi_mask,
        calib,
        conf,
    );
}

/// Runs 3D stereo DIC on TIFF image paths.
/// `paths_cam0` and `paths_cam1` each contain `[ref, def_0, def_1, ...]`.
pub fn correlate3dFiles(
    allocator: std.mem.Allocator,
    io: std.Io,
    paths_cam0: []const []const u8,
    paths_cam1: []const []const u8,
    roi_mask: []const bool,
    calib: calib_mod.Calib,
    conf: config.Config,
) !results_mod.DicResults {
    if (paths_cam0.len < 2 or paths_cam0.len != paths_cam1.len) {
        return error.ImageDimensionMismatch;
    }
    var ref_img = try image_mod.readTiff(allocator, paths_cam0[0]);
    const width = ref_img.width;
    const height = ref_img.height;
    image_mod.deinitImage(allocator, &ref_img);
    return correlate3dCore(
        allocator,
        io,
        .{ .file_paths = paths_cam0 },
        .{ .file_paths = paths_cam1 },
        width,
        height,
        roi_mask,
        calib,
        conf,
    );
}

pub fn shouldUpdateRef(
    img_num_def: usize,
    results: *const results_mod.ResultArrays,
    cond: config.IncrementalCond,
    threshold_val: f64,
) bool {
    if (cond == .off or img_num_def == 1) {
        return false;
    }
    return switch (cond) {
        .off => false,
        .image => blk: {
            const interval: usize = @intFromFloat(threshold_val);
            break :blk ((img_num_def - 1) % interval) == 0;
        },
        .iter => blk: {
            if (results.niter.len == 0) {
                break :blk false;
            }
            var sum: f64 = 0.0;
            for (results.niter) |val| {
                sum += @floatFromInt(val);
            }
            const mean = sum / @as(f64, @floatFromInt(results.niter.len));
            break :blk mean > threshold_val;
        },
        .cost => blk: {
            if (results.cost.len == 0) {
                break :blk false;
            }
            var sum: f64 = 0.0;
            for (results.cost) |val| {
                sum += val;
            }
            const mean = sum / @as(f64, @floatFromInt(results.cost.len));
            break :blk mean < threshold_val;
        },
    };
}

fn buildInterpolatorFromImage(
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    img: image_mod.Image,
    conf: config.Config,
) !interp_mod.Interpolator {
    if (conf.image_filter_kernel > 1) {
        var filtered = try image_mod.cloneImage(img, allocator);
        defer image_mod.deinitImage(allocator, &filtered);
        try image_mod.applyGaussianFilter(
            allocator,
            exec,
            conf.image_filter_kernel,
            conf.image_filter_sigma,
            &filtered,
        );
        return interp_mod.Interpolator.init(allocator, exec, conf.interp_routine, filtered);
    }
    return interp_mod.Interpolator.init(allocator, exec, conf.interp_routine, img);
}

fn buildInterpolatorFromFile(
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    path: []const u8,
    conf: config.Config,
) !interp_mod.Interpolator {
    var img = try image_mod.readTiff(allocator, path);
    defer image_mod.deinitImage(allocator, &img);
    if (conf.image_filter_kernel > 1) {
        try image_mod.applyGaussianFilter(
            allocator,
            exec,
            conf.image_filter_kernel,
            conf.image_filter_sigma,
            &img,
        );
    }
    return interp_mod.Interpolator.init(allocator, exec, conf.interp_routine, img);
}

fn basenameOf(path: []const u8) []const u8 {
    if (std.mem.lastIndexOfAny(u8, path, "/\\")) |idx| {
        return path[idx + 1 ..];
    }
    return path;
}

pub const ImageSource = union(enum) {
    in_memory: []const image_mod.Image,
    file_paths: []const []const u8,

    fn count(self: ImageSource) usize {
        return switch (self) {
            .in_memory => |imgs| imgs.len,
            .file_paths => |paths| paths.len,
        };
    }

    fn loadInterp(
        self: ImageSource,
        allocator: std.mem.Allocator,
        exec: *parachunkexec.ParaChunkExecutor,
        idx: usize,
        conf: config.Config,
    ) !interp_mod.Interpolator {
        return switch (self) {
            .in_memory => |imgs| buildInterpolatorFromImage(
                allocator,
                exec,
                imgs[idx],
                conf,
            ),
            .file_paths => |paths| buildInterpolatorFromFile(
                allocator,
                exec,
                paths[idx],
                conf,
            ),
        };
    }

    fn frameFilename(
        self: ImageSource,
        allocator: std.mem.Allocator,
        idx: usize,
    ) ![]u8 {
        return switch (self) {
            .in_memory => std.fmt.allocPrint(allocator, "array_img_{d}", .{idx}),
            .file_paths => |paths| allocator.dupe(u8, basenameOf(paths[idx])),
        };
    }
};

fn correlate2dCore(
    allocator: std.mem.Allocator,
    io: std.Io,
    source: ImageSource,
    width: usize,
    height: usize,
    roi_mask: []const bool,
    conf: config.Config,
) !results_mod.DicResults {
    try config.validateConfig(conf, width, height, roi_mask);

    var mwconf = try config.initMultiwindowConfig(allocator, conf, width, height);
    defer mwconf.deinit(allocator);

    const snapped_seeds = try config.snapSeedsToGrid(allocator, conf, roi_mask, width, height);
    defer allocator.free(snapped_seeds);

    const worker_budget = scalingpolicy.resolveWorkerBudget(conf.num_threads);
    var pool = scalingpolicy.ManagedThreadPool.init(allocator, worker_budget);
    defer pool.deinit();
    var exec = pool.executor();

    const num_def_img = source.count() - 1;
    const num_params = config.numShapeParams(conf.shape_func);

    var pyramid = multiwindow_mod.MultiwindowPyramid.init(mwconf);
    defer pyramid.deinit(allocator);

    const uses_pyramid = conf.corr_strategy == .fft_multi_win or
        conf.seed_strategy == .fft_multi_win;
    var ss_grid_l: subset_mod.SubsetGrid = if (uses_pyramid) blk: {
        try pyramid.build(allocator, roi_mask, conf, width, height);
        break :blk try pyramid.back().grid.clone(allocator);
    } else try subset_mod.createGrid(
        allocator,
        roi_mask,
        conf.subset_step,
        conf.subset_size,
        conf.subset_size,
        width,
        height,
        conf.partial_subset,
    );
    defer ss_grid_l.deinit(allocator);

    var ss_grid_l_0 = try ss_grid_l.clone(allocator);
    defer ss_grid_l_0.deinit(allocator);

    var out_results = try results_mod.initDicResults(allocator, num_def_img, ss_grid_l.num);
    errdefer results_mod.deinitDicResults(allocator, &out_results);
    results_mod.setCoordinates(&out_results, &ss_grid_l_0);
    const t_total_0 = std.Io.Clock.awake.now(io);
    printHeader(
        false,
        width,
        height,
        ss_grid_l_0.num,
        num_def_img,
        exec.workers_num,
        conf,
    );

    var results_ref_l = try results_mod.ResultArrays.init(
        allocator,
        ss_grid_l.num,
        num_params,
    );
    defer results_ref_l.deinit(allocator);
    var results_def_l = try results_mod.ResultArrays.init(
        allocator,
        ss_grid_l.num,
        num_params,
    );
    defer results_def_l.deinit(allocator);

    var interp_ref_l = try source.loadInterp(allocator, &exec, 0, conf);
    defer interp_ref_l.deinit(allocator);

    for (1..(num_def_img + 1)) |img_num| {
        var interp_def_l = try source.loadInterp(allocator, &exec, img_num, conf);
        defer interp_def_l.deinit(allocator);

        if (conf.corr_strategy == .raster and conf.seed_strategy == .fft_single_win) {
            results_def_l.reset();
            try scans.runRaster(
                allocator,
                &exec,
                &interp_ref_l,
                &interp_def_l,
                &ss_grid_l,
                conf,
                &results_def_l,
            );
        } else if (conf.corr_strategy == .fft_multi_win or
            ((conf.corr_strategy == .raster or
                conf.corr_strategy == .raster_simd or
                conf.corr_strategy == .raster_repair or
                conf.corr_strategy == .rast_rel_simd) and
                conf.seed_strategy == .fft_multi_win))
        {
            if (shouldUpdateRef(
                img_num,
                &results_def_l,
                conf.incremental_cond,
                conf.incremental_val,
            )) {
                results_ref_l.copyFrom(results_def_l);
                interp_ref_l.deinit(allocator);
                interp_ref_l = try source.loadInterp(allocator, &exec, img_num - 1, conf);

                const roi_updated = try roi_update.propagateRoi(
                    allocator,
                    &results_def_l,
                    conf,
                    &ss_grid_l,
                    width,
                    height,
                );
                defer allocator.free(roi_updated);

                if (img_num > 1) {
                    var active_count: usize = 0;
                    for (0..ss_grid_l.num) |ii| {
                        if (!results_ref_l.valid_match[ii]) {
                            ss_grid_l.active_ss[ii] = false;
                        }
                        if (ss_grid_l.active_ss[ii]) {
                            active_count += 1;
                        }
                    }
                    ss_grid_l.active_total = active_count;
                }

                try pyramid.rebuildForNewReference(
                    allocator,
                    roi_updated,
                    &ss_grid_l,
                    results_ref_l.u,
                    results_ref_l.v,
                    conf,
                    width,
                    height,
                );
            }

            results_def_l.reset();
            if (conf.corr_strategy == .fft_multi_win) {
                try scans.runMultiwindowOnly(
                    allocator,
                    &exec,
                    &interp_ref_l,
                    &interp_def_l,
                    &pyramid,
                    conf,
                    &results_ref_l,
                    &results_def_l,
                );
            } else if (conf.corr_strategy == .rast_rel_simd) {
                try reliability_simd.runMultiwindowRastRelSimd(
                    allocator,
                    &exec,
                    &interp_ref_l,
                    &interp_def_l,
                    &pyramid,
                    conf,
                    &results_ref_l,
                    &results_def_l,
                );
            } else if (conf.corr_strategy == .raster_repair) {
                try scans.runMultiwindowRasterRepair(
                    allocator,
                    &exec,
                    &interp_ref_l,
                    &interp_def_l,
                    &pyramid,
                    conf,
                    &results_ref_l,
                    &results_def_l,
                );
            } else if (conf.corr_strategy == .raster_simd) {
                try scans.runMultiwindowRasterSimd(
                    allocator,
                    &exec,
                    &interp_ref_l,
                    &interp_def_l,
                    &pyramid,
                    conf,
                    &results_ref_l,
                    &results_def_l,
                );
            } else {
                try scans.runMultiwindowRasterScalar(
                    allocator,
                    &exec,
                    &interp_ref_l,
                    &interp_def_l,
                    &pyramid,
                    conf,
                    &results_ref_l,
                    &results_def_l,
                );
            }
        } else if (conf.corr_strategy == .reliability and
            conf.seed_strategy == .fft_single_win)
        {
            if (shouldUpdateRef(
                img_num,
                &results_def_l,
                conf.incremental_cond,
                conf.incremental_val,
            )) {
                results_ref_l.copyFrom(results_def_l);
                interp_ref_l.deinit(allocator);
                interp_ref_l = try source.loadInterp(allocator, &exec, img_num - 1, conf);

                if (img_num > 1) {
                    var active_count: usize = 0;
                    for (0..ss_grid_l.num) |ii| {
                        if (!results_ref_l.valid_match[ii]) {
                            ss_grid_l.active_ss[ii] = false;
                        }
                        if (ss_grid_l.active_ss[ii]) {
                            active_count += 1;
                        }
                    }
                    ss_grid_l.active_total = active_count;
                }

                for (0..ss_grid_l.num) |ii| {
                    if (ss_grid_l.active_ss[ii]) {
                        ss_grid_l.coords[2 * ii] += results_ref_l.u[ii];
                        ss_grid_l.coords[2 * ii + 1] += results_ref_l.v[ii];
                    }
                }
            }

            results_def_l.reset();
            try scans.runSinglewindowRg(
                allocator,
                &exec,
                &interp_ref_l,
                &interp_def_l,
                &ss_grid_l,
                conf,
                snapped_seeds,
                &results_ref_l,
                &results_def_l,
            );
        } else {
            if (shouldUpdateRef(
                img_num,
                &results_def_l,
                conf.incremental_cond,
                conf.incremental_val,
            )) {
                results_ref_l.copyFrom(results_def_l);
                interp_ref_l.deinit(allocator);
                interp_ref_l = try source.loadInterp(allocator, &exec, img_num - 1, conf);

                const roi_updated = try roi_update.propagateRoi(
                    allocator,
                    &results_def_l,
                    conf,
                    &ss_grid_l,
                    width,
                    height,
                );
                defer allocator.free(roi_updated);

                if (img_num > 1) {
                    var active_count: usize = 0;
                    for (0..ss_grid_l.num) |ii| {
                        if (!results_ref_l.valid_match[ii]) {
                            ss_grid_l.active_ss[ii] = false;
                        }
                        if (ss_grid_l.active_ss[ii]) {
                            active_count += 1;
                        }
                    }
                    ss_grid_l.active_total = active_count;
                }

                try pyramid.rebuildForNewReference(
                    allocator,
                    roi_updated,
                    &ss_grid_l,
                    results_ref_l.u,
                    results_ref_l.v,
                    conf,
                    width,
                    height,
                );
            }

            results_def_l.reset();
            if (conf.corr_strategy == .reliability_simd) {
                try reliability_simd.runMultiwindowRgSimd(
                    allocator,
                    &exec,
                    &interp_ref_l,
                    &interp_def_l,
                    &pyramid,
                    conf,
                    snapped_seeds,
                    &results_ref_l,
                    &results_def_l,
                );
            } else {
                switch (conf.corr_strategy) {
                    .raster => try scans.runMultiwindowRasterScalar(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        &results_ref_l,
                        &results_def_l,
                    ),
                    .raster_simd => try scans.runMultiwindowRasterSimd(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        &results_ref_l,
                        &results_def_l,
                    ),
                    .raster_repair => try scans.runMultiwindowRasterRepair(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        &results_ref_l,
                        &results_def_l,
                    ),
                    .rast_rel_simd => try reliability_simd.runMultiwindowRastRelSimd(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        &results_ref_l,
                        &results_def_l,
                    ),
                    .reliability_simd => try reliability_simd.runMultiwindowRgSimd(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        snapped_seeds,
                        &results_ref_l,
                        &results_def_l,
                    ),
                    .reliability => try scans.runMultiwindowRg(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        snapped_seeds,
                        &results_ref_l,
                        &results_def_l,
                    ),
                    .fft_multi_win => unreachable,
                }
            }
        }

        results_mod.storeFrame(&out_results, img_num - 1, &results_def_l, &ss_grid_l_0, conf.save);
        const frame_ms = @as(
            f64,
            @floatFromInt(t_total_0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds),
        ) / 1e6;
        printFrameSummary(
            conf.print_level,
            img_num,
            num_def_img,
            &results_def_l,
            frame_ms,
        );

        if (conf.save.output_results) {
            const fname = try source.frameFilename(allocator, img_num);
            defer allocator.free(fname);
            try results_def_l.writeToDisk2d(
                allocator,
                io,
                conf.save,
                &ss_grid_l_0,
                fname,
            );
        }
    }

    const total_ms = @as(
        f64,
        @floatFromInt(t_total_0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds),
    ) / 1e6;
    printFooter(conf.print_level, total_ms);
    return out_results;
}

fn printHeader(
    is_stereo: bool,
    width: usize,
    height: usize,
    num_ss: usize,
    num_frames: usize,
    workers: usize,
    conf: config.Config,
) void {
    if (conf.print_level == .none) {
        return;
    }
    const mode = if (is_stereo) "3D Stereo" else "2D";
    std.debug.print(
        "[felix] {s} DIC | {d}x{d} | subsets={d} (size={d}, step={d}) | " ++
            "frames={d} | threads={d}\n",
        .{
            mode,
            width,
            height,
            num_ss,
            conf.subset_size,
            conf.subset_step,
            num_frames,
            workers,
        },
    );
    if (is_stereo) {
        std.debug.print(
            "[felix] strat={s} | seed={s} | stereo_seed={s} | " ++
                "crit={s} | shape={s} | opt={s} | max_iter={d}\n",
            .{
                @tagName(conf.corr_strategy),
                @tagName(conf.seed_strategy),
                @tagName(conf.stereo_seed_strategy),
                @tagName(conf.corr_crit),
                @tagName(conf.shape_func),
                @tagName(conf.optimizer),
                conf.max_iter,
            },
        );
    } else {
        std.debug.print(
            "[felix] strat={s} | seed={s} | crit={s} | shape={s} | " ++
                "opt={s} | max_iter={d}\n",
            .{
                @tagName(conf.corr_strategy),
                @tagName(conf.seed_strategy),
                @tagName(conf.corr_crit),
                @tagName(conf.shape_func),
                @tagName(conf.optimizer),
                conf.max_iter,
            },
        );
    }
}

fn printFrameSummary(
    level: config.PrintLevel,
    frame_idx: usize,
    num_frames: usize,
    res: *const results_mod.ResultArrays,
    ms: f64,
) void {
    if (level != .frame and level != .detailed) {
        return;
    }
    var valid: usize = 0;
    var sum_cost: f64 = 0.0;
    for (0..res.num_ss) |ss| {
        if (res.valid_match[ss] and std.math.isFinite(res.cost[ss])) {
            valid += 1;
            sum_cost += res.cost[ss];
        }
    }
    const mean_c = if (valid > 0) sum_cost / @as(f64, @floatFromInt(valid)) else 0.0;
    std.debug.print(
        "[felix] frame {d}/{d} | valid={d}/{d} | mean_zncc={d:.4} | {d:.1} ms\n",
        .{ frame_idx, num_frames, valid, res.num_ss, mean_c, ms },
    );
}

fn printFooter(level: config.PrintLevel, total_ms: f64) void {
    if (level == .none) {
        return;
    }
    std.debug.print("[felix] done in {d:.1} ms\n", .{total_ms});
}

fn correlate3dCore(
    allocator: std.mem.Allocator,
    io: std.Io,
    source_l: ImageSource,
    source_r: ImageSource,
    width: usize,
    height: usize,
    roi_mask: []const bool,
    calib: calib_mod.Calib,
    conf: config.Config,
) !results_mod.DicResults {
    const t_total_0 = std.Io.Clock.awake.now(io);
    if (conf.corr_strategy == .fft_multi_win) {
        return error.UnsupportedIncrementalMethod;
    }
    try config.validateConfig(conf, width, height, roi_mask);

    var mwconf = try config.initMultiwindowConfig(allocator, conf, width, height);
    defer mwconf.deinit(allocator);

    const snapped_seeds = try config.snapSeedsToGrid(allocator, conf, roi_mask, width, height);
    defer allocator.free(snapped_seeds);

    const worker_budget = scalingpolicy.resolveWorkerBudget(conf.num_threads);
    var pool = scalingpolicy.ManagedThreadPool.init(allocator, worker_budget);
    defer pool.deinit();
    var exec = pool.executor();

    const num_def_img = source_l.count() - 1;
    const num_params = config.numShapeParams(conf.shape_func);

    var pyramid = multiwindow_mod.MultiwindowPyramid.init(mwconf);
    defer pyramid.deinit(allocator);

    const uses_pyramid = conf.corr_strategy == .fft_multi_win or
        conf.seed_strategy == .fft_multi_win;
    var ss_grid_l: subset_mod.SubsetGrid = if (uses_pyramid) blk: {
        try pyramid.build(allocator, roi_mask, conf, width, height);
        break :blk try pyramid.back().grid.clone(allocator);
    } else try subset_mod.createGrid(
        allocator,
        roi_mask,
        conf.subset_step,
        conf.subset_size,
        conf.subset_size,
        width,
        height,
        conf.partial_subset,
    );
    defer ss_grid_l.deinit(allocator);

    var ss_grid_l_0 = try ss_grid_l.clone(allocator);
    defer ss_grid_l_0.deinit(allocator);

    var out_results = try results_mod.initDicResultsWithStereo(
        allocator,
        num_def_img + 1,
        ss_grid_l.num,
        true,
    );
    errdefer results_mod.deinitDicResults(allocator, &out_results);
    results_mod.setCoordinates(&out_results, &ss_grid_l_0);

    var results_ref_l = try results_mod.ResultArrays.init(
        allocator,
        ss_grid_l.num,
        num_params,
    );
    defer results_ref_l.deinit(allocator);
    var results_def_l = try results_mod.ResultArrays.init(
        allocator,
        ss_grid_l.num,
        num_params,
    );
    defer results_def_l.deinit(allocator);
    var results_ref_r = try results_mod.ResultArrays.initWithStereo(
        allocator,
        ss_grid_l.num,
        num_params,
        true,
    );
    defer results_ref_r.deinit(allocator);
    var results_def_r = try results_mod.ResultArrays.initWithStereo(
        allocator,
        ss_grid_l.num,
        num_params,
        true,
    );
    defer results_def_r.deinit(allocator);

    const stereo_geom = stereo_mod.computeStereoGeometry(calib);
    printHeader(
        true,
        width,
        height,
        ss_grid_l_0.num,
        num_def_img,
        exec.workers_num,
        conf,
    );

    var interp_ref_l = try source_l.loadInterp(allocator, &exec, 0, conf);
    defer interp_ref_l.deinit(allocator);

    // Frame 0: stereo reconstruction of reference pair (cam0_ref, cam1_ref)
    {
        const t_f0 = std.Io.Clock.awake.now(io);
        var interp_ref_r = try source_r.loadInterp(allocator, &exec, 0, conf);
        defer interp_ref_r.deinit(allocator);

        switch (conf.stereo_seed_strategy) {
            .epipolar_fft, .epipolar_then_prev_frame => {
                const use_simd_rg = conf.corr_strategy != .raster and
                    conf.corr_strategy != .reliability;
                if (use_simd_rg) {
                    try reliability_simd.runSinglewindowRgStereoSimd(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_ref_r,
                        &ss_grid_l_0,
                        conf,
                        snapped_seeds,
                        &results_ref_l,
                        .{ .fundamental = stereo_geom.fundamental },
                        &results_ref_r,
                    );
                } else {
                    try scans.runSinglewindowRgStereo(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_ref_r,
                        &ss_grid_l_0,
                        conf,
                        snapped_seeds,
                        &results_ref_l,
                        .{ .fundamental = stereo_geom.fundamental },
                        &results_ref_r,
                    );
                }
            },
            .fft_multi_win, .fft_multi_win_then_prev_frame => {
                if (conf.corr_strategy == .reliability_simd) {
                    try reliability_simd.runMultiwindowRgSimd(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_ref_r,
                        &pyramid,
                        conf,
                        snapped_seeds,
                        &results_ref_l,
                        &results_ref_r,
                    );
                } else {
                    try scans.runMultiwindowRg(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_ref_r,
                        &pyramid,
                        conf,
                        snapped_seeds,
                        &results_ref_l,
                        &results_ref_r,
                    );
                }
            },
        }

        try stereo_mod.pixelToWorld(
            &exec,
            &ss_grid_l_0,
            calib,
            stereo_geom,
            &results_ref_l,
            &results_ref_r,
            &results_ref_r,
            true,
        );

        @memset(results_ref_l.conv, true);
        @memset(results_ref_l.valid_match, true);
        @memset(results_ref_l.cost, 1.0);
        results_mod.storeStereoFrame(
            &out_results,
            0,
            &results_ref_l,
            &results_ref_r,
            &ss_grid_l_0,
            conf.save,
        );
        const f0_ms = @as(
            f64,
            @floatFromInt(t_f0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds),
        ) / 1e6;
        if (conf.print_level == .detailed) {
            std.debug.print("[felix] frame 0 stereo | {d:.1} ms\n", .{f0_ms});
        }
    }

    for (1..(num_def_img + 1)) |img_num| {
        const t_frame = std.Io.Clock.awake.now(io);
        var interp_def_l = try source_l.loadInterp(allocator, &exec, img_num, conf);
        defer interp_def_l.deinit(allocator);
        var interp_def_r = try source_r.loadInterp(allocator, &exec, img_num, conf);
        defer interp_def_r.deinit(allocator);

        const do_update = shouldUpdateRef(
            img_num,
            &results_def_l,
            conf.incremental_cond,
            conf.incremental_val,
        );

        switch (conf.seed_strategy) {
            .fft_single_win => {
                if (do_update) {
                    results_ref_l.copyFrom(results_def_l);
                    results_ref_r.copyFrom(results_def_r);
                    interp_ref_l.deinit(allocator);
                    interp_ref_l = try source_l.loadInterp(
                        allocator,
                        &exec,
                        img_num - 1,
                        conf,
                    );

                    if (img_num > 1) {
                        var active_count: usize = 0;
                        for (0..ss_grid_l.num) |ii| {
                            if (!results_ref_l.valid_match[ii]) {
                                ss_grid_l.active_ss[ii] = false;
                            }
                            if (ss_grid_l.active_ss[ii]) {
                                active_count += 1;
                            }
                        }
                        ss_grid_l.active_total = active_count;
                    }
                    for (0..ss_grid_l.num) |ii| {
                        if (ss_grid_l.active_ss[ii]) {
                            ss_grid_l.coords[2 * ii] += results_ref_l.u[ii];
                            ss_grid_l.coords[2 * ii + 1] += results_ref_l.v[ii];
                        }
                    }
                }

                results_def_l.reset();
                results_def_r.reset();

                try scans.runSinglewindowRg(
                    allocator,
                    &exec,
                    &interp_ref_l,
                    &interp_def_l,
                    &ss_grid_l,
                    conf,
                    snapped_seeds,
                    &results_ref_l,
                    &results_def_l,
                );
                try scans.runSinglewindowRgStereo(
                    allocator,
                    &exec,
                    &interp_ref_l,
                    &interp_def_r,
                    &ss_grid_l,
                    conf,
                    snapped_seeds,
                    &results_ref_l,
                    .{
                        .fundamental = stereo_geom.fundamental,
                        .temporal_u = results_def_l.u,
                        .temporal_v = results_def_l.v,
                    },
                    &results_def_r,
                );
                try stereo_mod.pixelToWorld(
                    &exec,
                    &ss_grid_l_0,
                    calib,
                    stereo_geom,
                    &results_def_l,
                    &results_ref_r,
                    &results_def_r,
                    false,
                );
            },
            .fft_multi_win => {
                if (do_update) {
                    results_ref_l.copyFrom(results_def_l);
                    results_ref_r.copyFrom(results_def_r);
                    interp_ref_l.deinit(allocator);
                    interp_ref_l = try source_l.loadInterp(
                        allocator,
                        &exec,
                        img_num - 1,
                        conf,
                    );

                    const roi_updated = try roi_update.propagateRoi(
                        allocator,
                        &results_def_l,
                        conf,
                        &ss_grid_l,
                        width,
                        height,
                    );
                    defer allocator.free(roi_updated);

                    if (img_num > 1) {
                        var active_count: usize = 0;
                        for (0..ss_grid_l.num) |ii| {
                            if (!results_ref_l.valid_match[ii]) {
                                ss_grid_l.active_ss[ii] = false;
                            }
                            if (ss_grid_l.active_ss[ii]) {
                                active_count += 1;
                            }
                        }
                        ss_grid_l.active_total = active_count;
                    }

                    try pyramid.rebuildForNewReference(
                        allocator,
                        roi_updated,
                        &ss_grid_l,
                        results_ref_l.u,
                        results_ref_l.v,
                        conf,
                        width,
                        height,
                    );
                }

                results_def_l.reset();
                results_def_r.reset();

                switch (conf.corr_strategy) {
                    .raster => try scans.runMultiwindowRasterScalar(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        &results_ref_l,
                        &results_def_l,
                    ),
                    .raster_simd => try scans.runMultiwindowRasterSimd(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        &results_ref_l,
                        &results_def_l,
                    ),
                    .raster_repair => try scans.runMultiwindowRasterRepair(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        &results_ref_l,
                        &results_def_l,
                    ),
                    .rast_rel_simd => try reliability_simd.runMultiwindowRastRelSimd(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        &results_ref_l,
                        &results_def_l,
                    ),
                    .reliability_simd => try reliability_simd.runMultiwindowRgSimd(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        snapped_seeds,
                        &results_ref_l,
                        &results_def_l,
                    ),
                    .reliability => try scans.runMultiwindowRg(
                        allocator,
                        &exec,
                        &interp_ref_l,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        snapped_seeds,
                        &results_ref_l,
                        &results_def_l,
                    ),
                    .fft_multi_win => unreachable,
                }
                switch (conf.stereo_seed_strategy) {
                    .epipolar_fft => {
                        const use_simd_rg = conf.corr_strategy != .raster and
                            conf.corr_strategy != .reliability;
                        if (use_simd_rg) {
                            try reliability_simd.runSinglewindowRgStereoSimd(
                                allocator,
                                &exec,
                                &interp_ref_l,
                                &interp_def_r,
                                &pyramid.back().grid,
                                conf,
                                snapped_seeds,
                                &results_ref_l,
                                .{
                                    .fundamental = stereo_geom.fundamental,
                                    .temporal_u = results_def_l.u,
                                    .temporal_v = results_def_l.v,
                                },
                                &results_def_r,
                            );
                        } else {
                            try scans.runSinglewindowRgStereo(
                                allocator,
                                &exec,
                                &interp_ref_l,
                                &interp_def_r,
                                &pyramid.back().grid,
                                conf,
                                snapped_seeds,
                                &results_ref_l,
                                .{
                                    .fundamental = stereo_geom.fundamental,
                                    .temporal_u = results_def_l.u,
                                    .temporal_v = results_def_l.v,
                                },
                                &results_def_r,
                            );
                        }
                    },
                    .fft_multi_win => {
                        if (conf.corr_strategy == .reliability_simd) {
                            try reliability_simd.runMultiwindowRgSimd(
                                allocator,
                                &exec,
                                &interp_ref_l,
                                &interp_def_r,
                                &pyramid,
                                conf,
                                snapped_seeds,
                                &results_ref_l,
                                &results_def_r,
                            );
                        } else {
                            try scans.runMultiwindowRg(
                                allocator,
                                &exec,
                                &interp_ref_l,
                                &interp_def_r,
                                &pyramid,
                                conf,
                                snapped_seeds,
                                &results_ref_l,
                                &results_def_r,
                            );
                        }
                    },
                    .epipolar_then_prev_frame, .fft_multi_win_then_prev_frame => {
                        const finest = pyramid.back();
                        const nss = finest.grid.num;
                        for (0..nss) |ss| {
                            const ru = results_ref_r.u[ss];
                            const rv = results_ref_r.v[ss];
                            const tu = results_def_l.u[ss];
                            const tv = results_def_l.v[ss];
                            if (std.math.isFinite(ru) and std.math.isFinite(rv) and
                                std.math.isFinite(tu) and std.math.isFinite(tv))
                            {
                                finest.u[ss] = ru + tu;
                                finest.v[ss] = rv + tv;
                            } else {
                                finest.u[ss] = 0.0;
                                finest.v[ss] = 0.0;
                            }
                        }
                        switch (conf.corr_strategy) {
                            .raster => try scans.runFinestRasterScalar(
                                allocator,
                                &exec,
                                &interp_ref_l,
                                &interp_def_r,
                                finest,
                                conf,
                                &results_ref_l,
                                &results_def_r,
                            ),
                            .raster_simd => try scans.runFinestRasterSimd(
                                allocator,
                                &exec,
                                &interp_ref_l,
                                &interp_def_r,
                                finest,
                                conf,
                                &results_ref_l,
                                &results_def_r,
                            ),
                            .raster_repair => try scans.runFinestRasterRepair(
                                allocator,
                                &exec,
                                &interp_ref_l,
                                &interp_def_r,
                                finest,
                                conf,
                                &results_ref_l,
                                &results_def_r,
                            ),
                            .rast_rel_simd => try reliability_simd.runFinestRastRelSimd(
                                allocator,
                                &exec,
                                &interp_ref_l,
                                &interp_def_r,
                                finest,
                                conf,
                                &results_ref_l,
                                &results_def_r,
                            ),
                            .reliability => try scans.runSinglewindowRgStereo(
                                allocator,
                                &exec,
                                &interp_ref_l,
                                &interp_def_r,
                                &finest.grid,
                                conf,
                                snapped_seeds,
                                &results_ref_l,
                                .{
                                    .fundamental = stereo_geom.fundamental,
                                    .temporal_u = results_def_l.u,
                                    .temporal_v = results_def_l.v,
                                },
                                &results_def_r,
                            ),
                            .reliability_simd => try reliability_simd.runWarmStartRgSimd(
                                allocator,
                                &exec,
                                &interp_ref_l,
                                &interp_def_r,
                                &finest.grid,
                                conf,
                                snapped_seeds,
                                &results_ref_l,
                                &results_ref_r,
                                finest.u,
                                finest.v,
                                &results_def_r,
                            ),
                            .fft_multi_win => unreachable,
                        }
                    },
                }
                try stereo_mod.pixelToWorld(
                    &exec,
                    &ss_grid_l_0,
                    calib,
                    stereo_geom,
                    &results_def_l,
                    &results_ref_r,
                    &results_def_r,
                    false,
                );
            },
        }

        results_mod.storeStereoFrame(
            &out_results,
            img_num,
            &results_def_l,
            &results_def_r,
            &ss_grid_l_0,
            conf.save,
        );
        const frame_ms = @as(
            f64,
            @floatFromInt(t_frame.durationTo(std.Io.Clock.awake.now(io)).nanoseconds),
        ) / 1e6;
        printFrameSummary(
            conf.print_level,
            img_num,
            num_def_img,
            &results_def_r,
            frame_ms,
        );
    }

    const total_ms = @as(
        f64,
        @floatFromInt(t_total_0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds),
    ) / 1e6;
    printFooter(conf.print_level, total_ms);
    return out_results;
}
