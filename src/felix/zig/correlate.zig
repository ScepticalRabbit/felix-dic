// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const buildconfig = @import("buildconfig.zig");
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
    comptime InterpF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    img: image_mod.Image,
    conf: config.Config,
) !interp_mod.Interpolator(InterpF) {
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
        return interp_mod.Interpolator(InterpF).init(
            allocator,
            exec,
            conf.interp_routine,
            filtered,
        );
    }
    return interp_mod.Interpolator(InterpF).init(allocator, exec, conf.interp_routine, img);
}

fn buildInterpolatorFromFile(
    comptime InterpF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    path: []const u8,
    conf: config.Config,
) !interp_mod.Interpolator(InterpF) {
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
    return interp_mod.Interpolator(InterpF).init(allocator, exec, conf.interp_routine, img);
}

fn imageToSlice(
    comptime InterpF: type,
    allocator: std.mem.Allocator,
    img: image_mod.Image,
) ![]InterpF {
    const num_px = img.width * img.height;
    const out = try allocator.alloc(InterpF, num_px);
    for (0..img.height) |yy| {
        const row_off = yy * img.width;
        for (0..img.width) |xx| {
            out[row_off + xx] = @floatCast(image_mod.getPixelF64(img, xx, yy));
        }
    }
    return out;
}

fn loadRawImageFromMemory(
    comptime InterpF: type,
    allocator: std.mem.Allocator,
    img: image_mod.Image,
) ![]InterpF {
    return imageToSlice(InterpF, allocator, img);
}

fn loadRawImageFromFile(
    comptime InterpF: type,
    allocator: std.mem.Allocator,
    path: []const u8,
) ![]InterpF {
    var img = try image_mod.readTiff(allocator, path);
    defer image_mod.deinitImage(allocator, &img);
    return imageToSlice(InterpF, allocator, img);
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
        comptime InterpF: type,
        allocator: std.mem.Allocator,
        exec: *parachunkexec.ParaChunkExecutor,
        idx: usize,
        conf: config.Config,
    ) !interp_mod.Interpolator(InterpF) {
        return switch (self) {
            .in_memory => |imgs| buildInterpolatorFromImage(
                InterpF,
                allocator,
                exec,
                imgs[idx],
                conf,
            ),
            .file_paths => |paths| buildInterpolatorFromFile(
                InterpF,
                allocator,
                exec,
                paths[idx],
                conf,
            ),
        };
    }

    fn loadImage(
        self: ImageSource,
        comptime InterpF: type,
        allocator: std.mem.Allocator,
        idx: usize,
    ) ![]InterpF {
        return switch (self) {
            .in_memory => |imgs| loadRawImageFromMemory(
                InterpF,
                allocator,
                imgs[idx],
            ),
            .file_paths => |paths| loadRawImageFromFile(
                InterpF,
                allocator,
                paths[idx],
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
    return switch (conf.precision_mode) {
        .pure_f32 => correlate2dTyped(
            f32,
            f32,
            allocator,
            io,
            source,
            width,
            height,
            roi_mask,
            conf,
        ),
        .pure_f64, .hybrid_fft_f32 => correlate2dTyped(
            f64,
            f64,
            allocator,
            io,
            source,
            width,
            height,
            roi_mask,
            conf,
        ),
        .hybrid_solv_mixed => correlate2dTyped(
            f32,
            f64,
            allocator,
            io,
            source,
            width,
            height,
            roi_mask,
            conf,
        ),
    };
}

fn correlate2dTyped(
    comptime InterpF: type,
    comptime SolverF: type,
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
        conf.seed_strategy == .fft_multi_win or
        conf.seed_strategy == .fft_multi_win_then_prev_frame;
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

    const is_gpu = conf.corr_strategy == .raster_gpu or
        conf.corr_strategy == .raster_repair_gpu;
    if (is_gpu) {
        if (comptime !buildconfig.gpu_enabled) {
            return error.GpuNotEnabled;
        }
    }

    var interp_ref_l: ?interp_mod.Interpolator(InterpF) = if (!is_gpu)
        try source.loadInterp(InterpF, allocator, &exec, 0, conf)
    else
        null;
    defer if (interp_ref_l) |*iref| iref.deinit(allocator);

    const t_ref0 = std.Io.Clock.awake.now(io);
    var ref_img_f: ?[]InterpF = if (is_gpu)
        try source.loadImage(InterpF, allocator, 0)
    else
        null;
    defer if (ref_img_f) |buf| allocator.free(buf);
    const host_ref_ms = @as(
        f64,
        @floatFromInt(t_ref0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds),
    ) / 1e6;

    var prof_buf: std.ArrayList(u8) = .empty;
    defer prof_buf.deinit(allocator);
    if (is_gpu and conf.gpu_profile_csv != null) {
        try prof_buf.appendSlice(
            allocator,
            "frame,host_io_prep_ms,host_other_ms,host_total_ms," ++
                "h2d_ms,d2h_ms,transfer_total_ms," ++
                "bspline_ms,fft_plan_ms,fft_exec_ms,icgn_ms,repair_ms," ++
                "gpu_compute_ms,gpu_alloc_sync_ms,gpu_call_total_ms," ++
                "frame_end_to_end_ms\n",
        );
    }

    var gpu_ws: ?*anyopaque = null;
    if (is_gpu) {
        if (comptime buildconfig.gpu_enabled) {
            const felix_hip = @import("felix_hip");
            gpu_ws = @ptrCast(try felix_hip.createWorkspace());
        }
    }
    defer if (gpu_ws) |ws_ptr| {
        if (comptime buildconfig.gpu_enabled) {
            const felix_hip = @import("felix_hip");
            felix_hip.destroyWorkspace(@ptrCast(@alignCast(ws_ptr)));
        }
    };

    for (1..(num_def_img + 1)) |img_num| {
        if (is_gpu) {
            if (comptime buildconfig.gpu_enabled) {
                const felix_hip = @import("felix_hip");
                const t_fr0 = std.Io.Clock.awake.now(io);
                const def_img_f = try source.loadImage(
                    InterpF,
                    allocator,
                    img_num,
                );
                defer allocator.free(def_img_f);
                const t_load1 = std.Io.Clock.awake.now(io);
                const host_load_ms = @as(
                    f64,
                    @floatFromInt(t_fr0.durationTo(t_load1).nanoseconds),
                ) / 1e6 + (if (img_num == 1) host_ref_ms else 0.0);

                if (shouldUpdateRef(
                    img_num,
                    &results_def_l,
                    conf.incremental_cond,
                    conf.incremental_val,
                )) {
                    results_ref_l.copyFrom(results_def_l);
                    if (ref_img_f) |old_ref| {
                        allocator.free(old_ref);
                    }
                    ref_img_f = try source.loadImage(
                        InterpF,
                        allocator,
                        img_num - 1,
                    );
                    if (gpu_ws) |ws_ptr| {
                        felix_hip.invalidateWorkspaceRef(@ptrCast(@alignCast(ws_ptr)));
                    }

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

                    if (conf.seed_strategy == .fft_single_win) {
                        for (0..ss_grid_l.num) |ii| {
                            if (ss_grid_l.active_ss[ii]) {
                                ss_grid_l.coords[2 * ii] += results_ref_l.u[ii];
                                ss_grid_l.coords[2 * ii + 1] += results_ref_l.v[ii];
                            }
                        }
                    } else {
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
                }

                results_def_l.reset();
                var gpu_tm: felix_hip.Timings = std.mem.zeroes(felix_hip.Timings);
                const tm_ptr: ?*felix_hip.Timings = if (conf.gpu_profile_csv != null)
                    &gpu_tm
                else
                    null;
                try runGpuFrame(
                    InterpF,
                    SolverF,
                    allocator,
                    ref_img_f.?,
                    def_img_f,
                    width,
                    height,
                    &ss_grid_l,
                    &pyramid,
                    conf,
                    tm_ptr,
                    gpu_ws,
                    &results_def_l,
                );
                if (conf.incremental_cond != .off) {
                    const active_grid = if (conf.seed_strategy == .fft_single_win)
                        &ss_grid_l
                    else
                        &pyramid.levels.items[pyramid.levels.items.len - 1].grid;
                    for (0..active_grid.num) |ss| {
                        if (active_grid.active_ss[ss]) {
                            results_def_l.u[ss] += results_ref_l.u[ss];
                            results_def_l.v[ss] += results_ref_l.v[ss];
                        }
                    }
                }
                if (conf.gpu_profile_csv != null) {
                    const frame_ms = @as(
                        f64,
                        @floatFromInt(
                            t_fr0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds,
                        ),
                    ) / 1e6 + (if (img_num == 1) host_ref_ms else 0.0);
                    const xfer_ms = gpu_tm.h2d_ms + gpu_tm.d2h_ms;
                    const gpu_comp_ms = gpu_tm.bspline_ms + gpu_tm.fft_plan_ms +
                        gpu_tm.fft_exec_ms + gpu_tm.icgn_ms + gpu_tm.repair_ms;
                    const gpu_ovh_ms = @max(0.0, gpu_tm.total_ms - xfer_ms - gpu_comp_ms);
                    const host_other_ms = @max(0.0, frame_ms - host_load_ms - gpu_tm.total_ms);
                    const host_tot_ms = host_load_ms + host_other_ms;
                    var line_buf: [512]u8 = undefined;
                    const line = try std.fmt.bufPrint(
                        &line_buf,
                        "{d},{d:.3},{d:.3},{d:.3},{d:.3},{d:.3},{d:.3}," ++
                            "{d:.3},{d:.3},{d:.3},{d:.3},{d:.3},{d:.3}," ++
                            "{d:.3},{d:.3},{d:.3}\n",
                        .{
                            img_num,
                            host_load_ms,
                            host_other_ms,
                            host_tot_ms,
                            gpu_tm.h2d_ms,
                            gpu_tm.d2h_ms,
                            xfer_ms,
                            gpu_tm.bspline_ms,
                            gpu_tm.fft_plan_ms,
                            gpu_tm.fft_exec_ms,
                            gpu_tm.icgn_ms,
                            gpu_tm.repair_ms,
                            gpu_comp_ms,
                            gpu_ovh_ms,
                            gpu_tm.total_ms,
                            frame_ms,
                        },
                    );
                    try prof_buf.appendSlice(allocator, line);
                }
            }
        } else {
            var interp_def_l = try source.loadInterp(InterpF, allocator, &exec, img_num, conf);
            defer interp_def_l.deinit(allocator);
            const iref_ptr = &interp_ref_l.?;

            if (conf.corr_strategy == .raster and conf.seed_strategy == .fft_single_win) {
                results_def_l.reset();
                try scans.runRaster(
                    InterpF,
                    SolverF,
                    allocator,
                    &exec,
                    iref_ptr,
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
                    (conf.seed_strategy == .fft_multi_win or
                        conf.seed_strategy == .fft_multi_win_then_prev_frame)))
            {
                if (shouldUpdateRef(
                    img_num,
                    &results_def_l,
                    conf.incremental_cond,
                    conf.incremental_val,
                )) {
                    results_ref_l.copyFrom(results_def_l);
                    iref_ptr.deinit(allocator);
                    interp_ref_l = try source.loadInterp(
                        InterpF,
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
                if (conf.corr_strategy == .fft_multi_win) {
                    try scans.runMultiwindowOnly(
                        InterpF,
                        SolverF,
                        allocator,
                        &exec,
                        &interp_ref_l.?,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        &results_ref_l,
                        &results_def_l,
                    );
                } else if (conf.corr_strategy == .rast_rel_simd) {
                    try reliability_simd.runMultiwindowRastRelSimd(
                        InterpF,
                        SolverF,
                        allocator,
                        &exec,
                        &interp_ref_l.?,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        &results_ref_l,
                        &results_def_l,
                    );
                } else if (conf.corr_strategy == .raster_repair) {
                    try scans.runMultiwindowRasterRepair(
                        InterpF,
                        SolverF,
                        allocator,
                        &exec,
                        &interp_ref_l.?,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        &results_ref_l,
                        &results_def_l,
                    );
                } else if (conf.corr_strategy == .raster_simd) {
                    try scans.runMultiwindowRasterSimd(
                        InterpF,
                        SolverF,
                        allocator,
                        &exec,
                        &interp_ref_l.?,
                        &interp_def_l,
                        &pyramid,
                        conf,
                        &results_ref_l,
                        &results_def_l,
                    );
                } else {
                    try scans.runMultiwindowRasterScalar(
                        InterpF,
                        SolverF,
                        allocator,
                        &exec,
                        &interp_ref_l.?,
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
                    iref_ptr.deinit(allocator);
                    interp_ref_l = try source.loadInterp(
                        InterpF,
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
                try scans.runSinglewindowRg(
                    InterpF,
                    SolverF,
                    allocator,
                    &exec,
                    &interp_ref_l.?,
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
                    iref_ptr.deinit(allocator);
                    interp_ref_l = try source.loadInterp(
                        InterpF,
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
                if (conf.corr_strategy == .reliability_simd) {
                    try reliability_simd.runMultiwindowRgSimd(
                        InterpF,
                        SolverF,
                        allocator,
                        &exec,
                        &interp_ref_l.?,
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
                            InterpF,
                            SolverF,
                            allocator,
                            &exec,
                            &interp_ref_l.?,
                            &interp_def_l,
                            &pyramid,
                            conf,
                            &results_ref_l,
                            &results_def_l,
                        ),
                        .raster_simd => try scans.runMultiwindowRasterSimd(
                            InterpF,
                            SolverF,
                            allocator,
                            &exec,
                            &interp_ref_l.?,
                            &interp_def_l,
                            &pyramid,
                            conf,
                            &results_ref_l,
                            &results_def_l,
                        ),
                        .raster_repair => try scans.runMultiwindowRasterRepair(
                            InterpF,
                            SolverF,
                            allocator,
                            &exec,
                            &interp_ref_l.?,
                            &interp_def_l,
                            &pyramid,
                            conf,
                            &results_ref_l,
                            &results_def_l,
                        ),
                        .rast_rel_simd => try reliability_simd.runMultiwindowRastRelSimd(
                            InterpF,
                            SolverF,
                            allocator,
                            &exec,
                            &interp_ref_l.?,
                            &interp_def_l,
                            &pyramid,
                            conf,
                            &results_ref_l,
                            &results_def_l,
                        ),
                        .reliability_simd => try reliability_simd.runMultiwindowRgSimd(
                            InterpF,
                            SolverF,
                            allocator,
                            &exec,
                            &interp_ref_l.?,
                            &interp_def_l,
                            &pyramid,
                            conf,
                            snapped_seeds,
                            &results_ref_l,
                            &results_def_l,
                        ),
                        .reliability => try scans.runMultiwindowRg(
                            InterpF,
                            SolverF,
                            allocator,
                            &exec,
                            &interp_ref_l.?,
                            &interp_def_l,
                            &pyramid,
                            conf,
                            snapped_seeds,
                            &results_ref_l,
                            &results_def_l,
                        ),
                        .raster_gpu, .raster_repair_gpu => unreachable,
                        .fft_multi_win => unreachable,
                    }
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
    if (is_gpu) {
        if (conf.gpu_profile_csv) |csv_path| {
            try std.Io.Dir.cwd().writeFile(io, .{
                .sub_path = csv_path,
                .data = prof_buf.items,
            });
        }
    }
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
    if (conf.corr_strategy == .fft_multi_win or
        conf.corr_strategy == .raster_gpu or
        conf.corr_strategy == .raster_repair_gpu)
    {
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
        conf.seed_strategy == .fft_multi_win or
        conf.seed_strategy == .fft_multi_win_then_prev_frame;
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

    var interp_ref_l = try source_l.loadInterp(f64, allocator, &exec, 0, conf);
    defer interp_ref_l.deinit(allocator);

    // Frame 0: stereo reconstruction of reference pair (cam0_ref, cam1_ref)
    {
        const t_f0 = std.Io.Clock.awake.now(io);
        var interp_ref_r = try source_r.loadInterp(f64, allocator, &exec, 0, conf);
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
                        f64,
                        f64,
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
                        f64,
                        f64,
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
        var interp_def_l = try source_l.loadInterp(f64, allocator, &exec, img_num, conf);
        defer interp_def_l.deinit(allocator);
        var interp_def_r = try source_r.loadInterp(f64, allocator, &exec, img_num, conf);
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
                        f64,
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
                    f64,
                    f64,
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
            .fft_multi_win, .fft_multi_win_then_prev_frame => {
                if (do_update) {
                    results_ref_l.copyFrom(results_def_l);
                    results_ref_r.copyFrom(results_def_r);
                    interp_ref_l.deinit(allocator);
                    interp_ref_l = try source_l.loadInterp(
                        f64,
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
                        f64,
                        f64,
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
                        f64,
                        f64,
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
                        f64,
                        f64,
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
                        f64,
                        f64,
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
                        f64,
                        f64,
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
                        f64,
                        f64,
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
                    .raster_gpu, .raster_repair_gpu => unreachable,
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
                                f64,
                                f64,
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
                                f64,
                                f64,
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
                                f64,
                                f64,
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
                                f64,
                                f64,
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
                                f64,
                                f64,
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
                                f64,
                                f64,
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
                                f64,
                                f64,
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
                            .raster_gpu, .raster_repair_gpu => unreachable,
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

fn runGpuFrame(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    img_ref: []const InterpF,
    img_def: []const InterpF,
    width: usize,
    height: usize,
    ss_grid: *const subset_mod.SubsetGrid,
    pyramid: *const multiwindow_mod.MultiwindowPyramid,
    conf: config.Config,
    timings_out: ?*anyopaque,
    workspace: ?*anyopaque,
    results_def: *results_mod.ResultArrays,
) !void {
    if (comptime !buildconfig.gpu_enabled) {
        return error.GpuNotEnabled;
    } else {
        const felix_hip = @import("felix_hip");

        const is_single_win = conf.seed_strategy == .fft_single_win;
        const pyr_levels = pyramid.levels.items.len;
        const num_levels: usize = if (is_single_win) 1 else pyr_levels;
        const level_descs = try allocator.alloc(
            felix_hip.MwLevelDesc(InterpF),
            num_levels,
        );
        defer allocator.free(level_descs);

        // Allocate f32 coordinate conversions only when InterpF == f32.
        const coords_f32_list: ?[][]f32 = if (InterpF == f32)
            try allocator.alloc([]f32, num_levels)
        else
            null;
        var coords_inited: usize = 0;
        defer if (coords_f32_list) |list| {
            for (0..coords_inited) |ii| {
                allocator.free(list[ii]);
            }
            allocator.free(list);
        };

        if (is_single_win) {
            const coords_slice: []const InterpF = if (InterpF == f64)
                ss_grid.coords
            else blk: {
                const cbuf = try allocator.alloc(f32, ss_grid.coords.len);
                for (ss_grid.coords, 0..) |val, jj| {
                    cbuf[jj] = @floatCast(val);
                }
                coords_f32_list.?[0] = cbuf;
                coords_inited += 1;
                break :blk cbuf;
            };
            const active_u8: []const u8 = @ptrCast(ss_grid.active_ss);
            const search_area = @max(2 * conf.max_disp, ss_grid.size_x);
            level_descs[0] = .{
                .num_ss = ss_grid.num,
                .grid_nx = @intCast(ss_grid.num_ss_x),
                .grid_ny = @intCast(ss_grid.num_ss_y),
                .step = ss_grid.step,
                .ss_size = ss_grid.size_x,
                .search_area = search_area,
                .coords = coords_slice,
                .active_ss = active_u8,
                .mask = ss_grid.mask,
                .seed_count = null,
                .seed_idx = null,
            };
        } else {
            for (pyramid.levels.items, 0..) |*lvl, ii| {
                const coords_slice: []const InterpF = if (InterpF == f64)
                    lvl.grid.coords
                else blk: {
                    const cbuf = try allocator.alloc(f32, lvl.grid.coords.len);
                    for (lvl.grid.coords, 0..) |val, jj| {
                        cbuf[jj] = @floatCast(val);
                    }
                    coords_f32_list.?[ii] = cbuf;
                    coords_inited += 1;
                    break :blk cbuf;
                };
                const active_u8: []const u8 = @ptrCast(lvl.grid.active_ss);
                const seed_idx_flat: ?[]const i32 = if (ii > 0 and lvl.seed_idx.len > 0)
                    @as([*]const i32, @ptrCast(lvl.seed_idx.ptr))[0..(lvl.seed_idx.len * 4)]
                else
                    null;
                level_descs[ii] = .{
                    .num_ss = lvl.grid.num,
                    .grid_nx = @intCast(lvl.grid.num_ss_x),
                    .grid_ny = @intCast(lvl.grid.num_ss_y),
                    .step = lvl.grid.step,
                    .ss_size = lvl.grid.size_x,
                    .search_area = pyramid.mwconf.search_area[ii],
                    .coords = coords_slice,
                    .active_ss = active_u8,
                    .mask = lvl.grid.mask,
                    .seed_count = if (ii > 0) lvl.seed_count else null,
                    .seed_idx = seed_idx_flat,
                };
            }
        }

        const finest_grid = if (is_single_win)
            ss_grid
        else
            &pyramid.levels.items[pyr_levels - 1].grid;
        const num_ss = finest_grid.num;
        if (num_ss == 0) {
            return;
        }

        const out_u = try allocator.alloc(SolverF, num_ss);
        defer allocator.free(out_u);
        const out_v = try allocator.alloc(SolverF, num_ss);
        defer allocator.free(out_v);
        const out_cost = try allocator.alloc(SolverF, num_ss);
        defer allocator.free(out_cost);
        const out_ftol = try allocator.alloc(SolverF, num_ss);
        defer allocator.free(out_ftol);
        const out_xtol = try allocator.alloc(SolverF, num_ss);
        defer allocator.free(out_xtol);
        const out_iter = try allocator.alloc(i32, num_ss);
        defer allocator.free(out_iter);
        const out_conv = try allocator.alloc(u8, num_ss);
        defer allocator.free(out_conv);
        const out_valid = try allocator.alloc(u8, num_ss);
        defer allocator.free(out_valid);
        const num_params = config.numShapeParams(conf.shape_func);
        const out_p = try allocator.alloc(SolverF, num_params * num_ss);
        defer allocator.free(out_p);

        var gpu_res = felix_hip.RasterResults(SolverF){
            .u = out_u,
            .v = out_v,
            .cost = out_cost,
            .ftol = out_ftol,
            .xtol = out_xtol,
            .iter = out_iter,
            .converged = out_conv,
            .valid_match = out_valid,
            .p = out_p,
            .timings = if (timings_out) |ptr|
                @as(*felix_hip.Timings, @ptrCast(@alignCast(ptr)))
            else
                null,
            .workspace = if (workspace) |ptr|
                @as(*felix_hip.Workspace, @ptrCast(@alignCast(ptr)))
            else
                null,
        };

        const oof_policy: i32 = switch (conf.out_of_frame) {
            .none => 0,
            .skip_centre => 1,
            .skip_full_subset => 2,
        };

        const raster_cfg = felix_hip.RasterConfig(SolverF){
            .px_hori = @intCast(width),
            .px_vert = @intCast(height),
            .ss_size = conf.subset_size,
            .max_iter = conf.max_iter,
            .out_of_frame_policy = oof_policy,
            .fft_filter = if (is_single_win) false else pyramid.mwconf.fft_filter,
            .fft_filter_radius = pyramid.mwconf.fft_filter_radius,
            .gpu_chunk_size = if (conf.gpu_chunking == .auto) 65536 else 0,
            .fft_use_f32 = conf.precision_mode.fftIsF32(),
            .temporal_seeding = conf.seed_strategy == .fft_multi_win_then_prev_frame,
            .image_filter_kernel = conf.image_filter_kernel,
            .interp_routine = if (conf.interp_routine == .hermite) 1 else 0,
            .corr_crit = switch (conf.corr_crit) {
                .ssd => 0,
                .nssd => 1,
                .znssd => 2,
            },
            .shape_func = switch (conf.shape_func) {
                .rigid => 0,
                .affine => 1,
                .quad => 2,
            },
            .optimizer = if (conf.optimizer == .falm) 1 else 0,
            .precision = @floatCast(conf.precision),
            .threshold = @floatCast(conf.threshold),
            .fft_filter_threshold = @floatCast(pyramid.mwconf.fft_filter_threshold),
            .fft_filter_corr_power = @floatCast(pyramid.mwconf.fft_filter_corr_power),
            .image_filter_sigma = @floatCast(conf.image_filter_sigma),
        };

        const do_repair = conf.corr_strategy == .raster_repair_gpu;
        const finest_neigh_flat: ?[]const i32 = if (do_repair and finest_grid.neigh.len > 0)
            @as([*]const i32, @ptrCast(finest_grid.neigh.ptr))[0..(finest_grid.neigh.len * 4)]
        else
            null;

        try felix_hip.runRaster(
            InterpF,
            SolverF,
            allocator,
            img_ref,
            img_def,
            raster_cfg,
            level_descs,
            do_repair,
            if (do_repair) finest_grid.neigh_count else null,
            finest_neigh_flat,
            &gpu_res,
        );

        for (0..num_ss) |ss| {
            results_def.u[ss] = @floatCast(out_u[ss]);
            results_def.v[ss] = @floatCast(out_v[ss]);
            results_def.cost[ss] = @floatCast(out_cost[ss]);
            results_def.ftol[ss] = @floatCast(out_ftol[ss]);
            results_def.xtol[ss] = @floatCast(out_xtol[ss]);
            results_def.niter[ss] = out_iter[ss];
            results_def.conv[ss] = out_conv[ss] != 0;
            results_def.valid_match[ss] = out_valid[ss] != 0;
            const p_base = ss * num_params;
            for (0..num_params) |kk| {
                results_def.p[p_base + kk] = @floatCast(out_p[p_base + kk]);
            }
        }
    }
}
