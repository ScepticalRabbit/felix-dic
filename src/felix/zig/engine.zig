// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const config = @import("config.zig");
const image_mod = @import("image.zig");
const interp_mod = @import("interp.zig");
const multiwindow_mod = @import("multiwindow.zig");
const parachunkexec = @import("parachunkexec.zig");
const results_mod = @import("results.zig");
const roi_update = @import("roi_update.zig");
const scalingpolicy = @import("scalingpolicy.zig");
const scans = @import("scans.zig");
const subset_mod = @import("subset.zig");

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
        var filtered = try img.clone(allocator);
        defer filtered.deinit(allocator);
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
    defer img.deinit(allocator);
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

pub fn calculate2dImages(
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
    return calculate2dCore(
        allocator,
        io,
        .{ .in_memory = images },
        width,
        height,
        roi_mask,
        conf,
    );
}

pub fn calculate2dFiles(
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
    ref_img.deinit(allocator);
    return calculate2dCore(
        allocator,
        io,
        .{ .file_paths = paths },
        width,
        height,
        roi_mask,
        conf,
    );
}

fn calculate2dCore(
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
    const num_params = conf.shape_func.numParams();

    var pyramid = multiwindow_mod.MultiwindowPyramid.init(mwconf);
    defer pyramid.deinit(allocator);

    var ss_grid_l: subset_mod.SubsetGrid = switch (conf.scan_method) {
        .multiwindow_rg, .multiwindow => blk: {
            try pyramid.build(allocator, roi_mask, conf, width, height);
            break :blk try pyramid.back().grid.clone(allocator);
        },
        .singlewindow_rg, .raster => try subset_mod.createGrid(
            allocator,
            roi_mask,
            conf.subset_step,
            conf.subset_size,
            conf.subset_size,
            width,
            height,
            conf.partial_subset,
        ),
    };
    defer ss_grid_l.deinit(allocator);

    var ss_grid_l_0 = try ss_grid_l.clone(allocator);
    defer ss_grid_l_0.deinit(allocator);

    var out_results = try results_mod.DicResults.init(allocator, num_def_img, ss_grid_l.num);
    errdefer out_results.deinit(allocator);
    out_results.setCoordinates(&ss_grid_l_0);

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

        switch (conf.scan_method) {
            .raster => {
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
            },
            .multiwindow => {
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
            },
            .singlewindow_rg => {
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
            },
            .multiwindow_rg => {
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
                try scans.runMultiwindowRg(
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
            },
        }

        out_results.storeFrame(img_num - 1, &results_def_l, &ss_grid_l_0, conf.save);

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

    return out_results;
}
