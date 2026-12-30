// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");

pub const CorrCrit = enum {
    ssd,
    nssd,
    znssd,
};

pub const OptimizerKind = enum {
    icgn,
    falm,
};

pub const ShapeFunc = enum {
    rigid,
    affine,
    quad,
};

pub fn numShapeParams(self: ShapeFunc) usize {
    return switch (self) {
        .rigid => 2,
        .affine => 6,
        .quad => 12,
    };
}

pub const InterpRoutine = enum {
    bspline,
    hermite,
};

pub const SeedStrategy = enum {
    fft_single_win,
    fft_multi_win,
    fft_multi_win_then_prev_frame,
};

pub const StereoSeedStrategy = enum {
    epipolar_fft,
    epipolar_then_prev_frame,
    fft_multi_win,
    fft_multi_win_then_prev_frame,
};

pub const CorrStrategy = enum {
    raster,
    raster_simd,
    raster_repair,
    raster_gpu,
    raster_repair_gpu,
    rast_rel_simd,
    reliability,
    reliability_simd,
    fft_multi_win,
};

pub const GpuChunking = enum {
    auto,
    off,
};

pub const OutOfFramePolicy = enum {
    none,
    skip_centre,
    skip_full_subset,
};

pub const PrintLevel = enum {
    none,
    summary,
    frame,
    detailed,
};

pub const IncrementalCond = enum {
    off,
    image,
    cost,
    iter,
};

pub const PrecisionMode = enum {
    pure_f32,
    pure_f64,
    hybrid_fft_f32,
    hybrid_solv_mixed,

    pub fn interpType(comptime mode: PrecisionMode) type {
        return switch (mode) {
            .pure_f32, .hybrid_solv_mixed => f32,
            .pure_f64, .hybrid_fft_f32 => f64,
        };
    }

    pub fn solverType(comptime mode: PrecisionMode) type {
        return switch (mode) {
            .pure_f32 => f32,
            .pure_f64, .hybrid_fft_f32, .hybrid_solv_mixed => f64,
        };
    }

    pub fn fftIsF32(mode: PrecisionMode) bool {
        return mode != .pure_f64;
    }
};

pub const SeedPoint = struct {
    x: i32,
    y: i32,
};

pub const SaveConfig = struct {
    output_results: bool = false,
    basepath: []const u8 = ".",
    binary: bool = false,
    prefix: []const u8 = "dic_results_",
    delimiter: []const u8 = ",",
    output_below_threshold: bool = false,
    shape_params: bool = false,
    precision: u8 = 8,
};

pub const MultiwindowParams = struct {
    overlap_frac: f64 = 0.0,
    subset_sizes: []const i32 = &.{},
    search_areas: []const i32 = &.{},
    fft_filter: bool = true,
    fft_filter_threshold: f64 = 3.0,
    fft_filter_radius: i32 = 3,
    fft_filter_corr_power: f64 = 2.0,
    fft_save: bool = false,
};

pub const MultiwindowConfig = struct {
    overlap: []i32,
    subset_size: []i32,
    search_area: []i32,
    fft_filter: bool,
    fft_filter_threshold: f64,
    fft_filter_radius: i32,
    fft_filter_corr_power: f64,
    fft_save: bool,

    pub fn deinit(self: *MultiwindowConfig, allocator: std.mem.Allocator) void {
        allocator.free(self.overlap);
        allocator.free(self.subset_size);
        allocator.free(self.search_area);
    }
};

pub const Config = struct {
    subset_size: i32 = 21,
    subset_step: i32 = 10,
    partial_subset: f64 = 1.0,
    partial_subset_multiwindow: f64 = 0.7,
    corr_crit: CorrCrit = .znssd,
    shape_func: ShapeFunc = .affine,
    optimizer: OptimizerKind = .icgn,
    interp_routine: InterpRoutine = .bspline,
    max_iter: i32 = 24,
    precision: f64 = 0.001,
    threshold: f64 = 0.9,
    num_threads: usize = 0,
    max_disp: i32 = 64,
    epi_search_distance: i32 = 100,
    epi_distance_threshold: i32 = 2,
    seed_strategy: SeedStrategy = .fft_multi_win,
    stereo_seed_strategy: StereoSeedStrategy = .epipolar_then_prev_frame,
    corr_strategy: CorrStrategy = .reliability,
    out_of_frame: OutOfFramePolicy = .skip_centre,
    print_level: PrintLevel = .none,
    incremental_cond: IncrementalCond = .off,
    incremental_val: f64 = 1.0,
    precision_mode: PrecisionMode = .hybrid_fft_f32,
    gpu_chunking: GpuChunking = .auto,
    gpu_profile_csv: ?[]const u8 = null,
    image_filter_kernel: i32 = 5,
    image_filter_sigma: f64 = 1.0,
    multiwindow: MultiwindowParams = .{},
    save: SaveConfig = .{},
    seeds: []const SeedPoint = &.{},
};

pub const ConfigError = error{
    InvalidSubsetSize,
    InvalidSubsetStep,
    InvalidPartialSubset,
    InvalidThreshold,
    InvalidPrecision,
    InvalidMaxDisp,
    InvalidImageFilter,
    InvalidIncrementalValue,
    InvalidMultiwindowConfig,
    InvalidSeed,
    EmptyRoiMask,
    RoiDimensionMismatch,
    ImageDimensionMismatch,
    UnsupportedIncrementalMethod,
    OutOfMemory,
};

pub fn validateConfig(
    conf: Config,
    width: usize,
    height: usize,
    roi_mask: []const bool,
) ConfigError!void {
    if (width == 0 or height == 0) {
        return error.ImageDimensionMismatch;
    }
    if (roi_mask.len != width * height) {
        return error.RoiDimensionMismatch;
    }
    if (conf.partial_subset < 0.0 or conf.partial_subset > 1.0) {
        return error.InvalidPartialSubset;
    }
    if (conf.partial_subset_multiwindow < 0.0 or
        conf.partial_subset_multiwindow > 1.0)
    {
        return error.InvalidPartialSubset;
    }
    if (conf.image_filter_kernel < 0 or @mod(conf.image_filter_kernel, 2) == 0) {
        return error.InvalidImageFilter;
    }
    if (conf.image_filter_kernel > 1 and conf.image_filter_sigma <= 0.0) {
        return error.InvalidImageFilter;
    }
    if (!(conf.threshold > 0.0 and conf.threshold < 1.0)) {
        return error.InvalidThreshold;
    }
    if (!(conf.precision > 0.0 and conf.precision < 1.0)) {
        return error.InvalidPrecision;
    }
    if (conf.subset_size <= 0) {
        return error.InvalidSubsetSize;
    }
    if (@mod(conf.subset_size, 2) == 0 and conf.corr_strategy != .fft_multi_win) {
        return error.InvalidSubsetSize;
    }
    if (conf.subset_step <= 0 or conf.subset_step > conf.subset_size) {
        return error.InvalidSubsetStep;
    }
    const is_plain_raster = conf.seed_strategy == .fft_single_win and
        (conf.corr_strategy == .raster or
            conf.corr_strategy == .raster_simd or
            conf.corr_strategy == .raster_repair or
            conf.corr_strategy == .rast_rel_simd);
    if (is_plain_raster and conf.incremental_cond != .off) {
        return error.UnsupportedIncrementalMethod;
    }
    if (conf.incremental_cond != .off) {
        if (!std.math.isFinite(conf.incremental_val)) {
            return error.InvalidIncrementalValue;
        }
        if (conf.incremental_cond == .image) {
            const rounded = @round(conf.incremental_val);
            if (conf.incremental_val <= 0.0 or rounded != conf.incremental_val) {
                return error.InvalidIncrementalValue;
            }
        }
    }
    if (conf.max_disp <= 0) {
        return error.InvalidMaxDisp;
    }
    const two_max: usize = @intCast(2 * conf.max_disp);
    if (two_max >= width or two_max >= height) {
        return error.InvalidMaxDisp;
    }
}

pub fn initMultiwindowConfig(
    allocator: std.mem.Allocator,
    conf: Config,
    width: usize,
    height: usize,
) ConfigError!MultiwindowConfig {
    const mw = conf.multiwindow;
    if (mw.subset_sizes.len != mw.search_areas.len) {
        return error.InvalidMultiwindowConfig;
    }
    if (mw.overlap_frac < 0.0 or mw.overlap_frac > 1.0) {
        return error.InvalidMultiwindowConfig;
    }
    if (conf.max_disp <= 0) {
        return error.InvalidMaxDisp;
    }
    const two_max_usize: usize = @intCast(2 * conf.max_disp);
    if (two_max_usize >= width or two_max_usize >= height) {
        return error.InvalidMaxDisp;
    }

    var ss_list: std.ArrayList(i32) = .empty;
    defer ss_list.deinit(allocator);
    var sa_list: std.ArrayList(i32) = .empty;
    defer sa_list.deinit(allocator);

    if (mw.subset_sizes.len > 0) {
        for (0..(mw.subset_sizes.len - 1)) |ii| {
            if (mw.subset_sizes[ii] < mw.subset_sizes[ii + 1]) {
                return error.InvalidMultiwindowConfig;
            }
            if (mw.search_areas[ii] < mw.search_areas[ii + 1]) {
                return error.InvalidMultiwindowConfig;
            }
        }
        try ss_list.appendSlice(allocator, mw.subset_sizes);
        try sa_list.appendSlice(allocator, mw.search_areas);
    } else {
        const two_max = 2 * conf.max_disp;
        const max_val = @max(two_max, conf.subset_size);
        const max_val_f: f64 = @floatFromInt(max_val);
        const max_exp: u32 = @intFromFloat(@floor(std.math.log2(max_val_f)));
        if (two_max >= conf.subset_size) {
            try ss_list.append(allocator, two_max);
            try sa_list.append(allocator, two_max);
        }
        var exp_val: i32 = @intCast(max_exp);
        while (exp_val >= 0) : (exp_val -= 1) {
            const pow2: i32 = @as(i32, 1) << @intCast(exp_val);
            if (pow2 >= conf.subset_size) {
                try ss_list.append(allocator, pow2);
                try sa_list.append(allocator, pow2);
            }
        }
    }

    for (0..ss_list.items.len) |ii| {
        if (ss_list.items[ii] > sa_list.items[ii]) {
            return error.InvalidMultiwindowConfig;
        }
    }

    var ov_list: std.ArrayList(i32) = .empty;
    defer ov_list.deinit(allocator);
    for (ss_list.items) |sz| {
        const step_f = @as(f64, @floatFromInt(sz)) * (1.0 - mw.overlap_frac);
        try ov_list.append(allocator, @intFromFloat(step_f));
    }

    const duplicate_last = ss_list.items.len > 0 and
        ss_list.items[ss_list.items.len - 1] == conf.subset_size and
        sa_list.items[sa_list.items.len - 1] == conf.subset_size and
        ov_list.items[ov_list.items.len - 1] == conf.subset_step;

    if (!duplicate_last) {
        try ov_list.append(allocator, conf.subset_step);
        try ss_list.append(allocator, conf.subset_size);
        try sa_list.append(allocator, conf.subset_size);
    }

    return MultiwindowConfig{
        .overlap = try ov_list.toOwnedSlice(allocator),
        .subset_size = try ss_list.toOwnedSlice(allocator),
        .search_area = try sa_list.toOwnedSlice(allocator),
        .fft_filter = mw.fft_filter,
        .fft_filter_threshold = mw.fft_filter_threshold,
        .fft_filter_radius = mw.fft_filter_radius,
        .fft_filter_corr_power = mw.fft_filter_corr_power,
        .fft_save = mw.fft_save,
    };
}

fn roundHalfToEven(val: f64) i32 {
    const fl = @floor(val);
    const diff = val - fl;
    if (diff < 0.5) {
        return @intFromFloat(fl);
    }
    if (diff > 0.5) {
        return @intFromFloat(fl + 1.0);
    }
    const fl_int: i32 = @intFromFloat(fl);
    if (@mod(fl_int, 2) == 0) {
        return fl_int;
    }
    return fl_int + 1;
}

pub fn snapSeedsToGrid(
    allocator: std.mem.Allocator,
    conf: Config,
    roi_mask: []const bool,
    width: usize,
    height: usize,
) ConfigError![]SeedPoint {
    if (conf.seeds.len == 0) {
        if (conf.corr_strategy != .reliability and
            conf.corr_strategy != .reliability_simd)
        {
            const out = try allocator.alloc(SeedPoint, 1);
            out[0] = .{ .x = 0, .y = 0 };
            return out;
        }
        return error.InvalidSeed;
    }

    var any_roi = false;
    for (roi_mask) |flag| {
        if (flag) {
            any_roi = true;
            break;
        }
    }
    if (!any_roi) {
        return error.EmptyRoiMask;
    }

    const px_hori: i32 = @intCast(width);
    const px_vert: i32 = @intCast(height);
    const half_ss = @divTrunc(conf.subset_size, 2);

    var snapped = try allocator.alloc(SeedPoint, conf.seeds.len);
    errdefer allocator.free(snapped);

    for (conf.seeds, 0..) |seed, idx| {
        if (seed.x < 0 or seed.x >= px_hori or seed.y < 0 or seed.y >= px_vert) {
            return error.InvalidSeed;
        }
        const corner_x = seed.x - half_ss;
        const corner_y = seed.y - half_ss;
        const ratio_x = @as(f64, @floatFromInt(corner_x)) /
            @as(f64, @floatFromInt(conf.subset_step));
        const ratio_y = @as(f64, @floatFromInt(corner_y)) /
            @as(f64, @floatFromInt(conf.subset_step));
        const new_x = roundHalfToEven(ratio_x) * conf.subset_step;
        const new_y = roundHalfToEven(ratio_y) * conf.subset_step;

        const max_x = new_x + half_ss + 1;
        const max_y = new_y + half_ss + 1;
        var yy = new_y;
        while (yy < max_y) : (yy += 1) {
            var xx = new_x;
            while (xx < max_x) : (xx += 1) {
                if (xx < 0 or xx >= px_hori or yy < 0 or yy >= px_vert) {
                    return error.InvalidSeed;
                }
                const mask_idx = @as(usize, @intCast(yy)) * width + @as(usize, @intCast(xx));
                if (!roi_mask[mask_idx]) {
                    return error.InvalidSeed;
                }
            }
        }
        snapped[idx] = .{ .x = new_x, .y = new_y };
    }

    return snapped;
}
