// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const felix = @import("felix.zig");
const correlate = @import("correlate.zig");
const results = @import("results.zig");
const image = @import("image.zig");
const interp_mod = @import("interp.zig");
const fourier = @import("fourier.zig");
const config = @import("config.zig");

fn makeSyntheticSpeckle(
    allocator: std.mem.Allocator,
    width: usize,
    height: usize,
    shift_x: f64,
    shift_y: f64,
) !felix.Image {
    const data = try allocator.alloc(f64, width * height);
    for (0..height) |yy| {
        const y_f = @as(f64, @floatFromInt(yy)) - shift_y;
        for (0..width) |xx| {
            const x_f = @as(f64, @floatFromInt(xx)) - shift_x;
            const val = 128.0 +
                40.0 * @sin(0.27 * x_f + 0.11 * y_f) * @cos(0.19 * y_f - 0.07 * x_f) +
                25.0 * @sin(0.53 * x_f - 0.41 * y_f) +
                15.0 * @cos(0.71 * y_f + 0.37 * x_f);
            data[yy * width + xx] = val;
        }
    }
    return felix.Image{
        .width = width,
        .height = height,
        .data = .{ .f64 = data },
    };
}

test "Bspline and Hermite interpolation and finite-difference derivatives" {
    const allocator = std.testing.allocator;
    var img = try makeSyntheticSpeckle(allocator, 64, 64, 0.0, 0.0);
    defer felix.deinitImage(allocator, &img);

    const routines = [_]felix.InterpRoutine{ .bspline, .hermite };
    for (routines) |routine| {
        var interp = try interp_mod.Interpolator(f64).init(allocator, null, routine, img);
        defer interp.deinit(allocator);

        // Exact reproduction at interior integer pixel centers
        const val_int = interp.eval(20.0, 25.0);
        try std.testing.expectApproxEqAbs(image.getPixelF64(img, 20, 25), val_int, 1e-9);

        // Central finite-difference check of analytical derivatives
        const sub_x: f64 = 24.37;
        const sub_y: f64 = 31.62;
        const eps: f64 = 1e-6;
        const iv = interp.evalAndDerivs(sub_x, sub_y);
        const fd_dx = (interp.eval(sub_x + eps, sub_y) - interp.eval(sub_x - eps, sub_y)) /
            (2.0 * eps);
        const fd_dy = (interp.eval(sub_x, sub_y + eps) - interp.eval(sub_x, sub_y - eps)) /
            (2.0 * eps);

        try std.testing.expectApproxEqAbs(fd_dx, iv.dfdx, 1e-5);
        try std.testing.expectApproxEqAbs(fd_dy, iv.dfdy, 1e-5);
        try std.testing.expectApproxEqAbs(interp.evalDx(sub_x, sub_y), iv.dfdx, 1e-12);
        try std.testing.expectApproxEqAbs(interp.evalDy(sub_x, sub_y), iv.dfdy, 1e-12);
    }
}

test "PocketFFT 2D cross-correlation subpixel peak recovery" {
    const allocator = std.testing.allocator;
    const true_u: f64 = 4.35;
    const true_v: f64 = -3.70;
    var ref_img = try makeSyntheticSpeckle(allocator, 96, 96, 0.0, 0.0);
    defer felix.deinitImage(allocator, &ref_img);
    var def_img = try makeSyntheticSpeckle(allocator, 96, 96, true_u, true_v);
    defer felix.deinitImage(allocator, &def_img);

    var interp_ref = try interp_mod.Interpolator(f64).init(allocator, null, .bspline, ref_img);
    defer interp_ref.deinit(allocator);
    var interp_def = try interp_mod.Interpolator(f64).init(allocator, null, .bspline, def_img);
    defer interp_def.deinit(allocator);

    var ws_f64 = try fourier.FftWorkspace(f64).init(allocator, 64, 64);
    defer ws_f64.deinit(allocator);
    const peak_f64 = ws_f64.singleWindowFftccPeakCentre(
        f64,
        48.0,
        48.0,
        0.0,
        0.0,
        32,
        32,
        &interp_ref,
        &interp_def,
    );
    try std.testing.expectApproxEqAbs(true_u, peak_f64.peak_x, 0.15);
    try std.testing.expectApproxEqAbs(true_v, peak_f64.peak_y, 0.15);

    var ws_f32 = try fourier.FftWorkspace(f32).init(allocator, 64, 64);
    defer ws_f32.deinit(allocator);
    const peak_f32 = ws_f32.singleWindowFftccPeakCentre(
        f64,
        48.0,
        48.0,
        0.0,
        0.0,
        32,
        32,
        &interp_ref,
        &interp_def,
    );
    try std.testing.expectApproxEqAbs(true_u, peak_f32.peak_x, 0.15);
    try std.testing.expectApproxEqAbs(true_v, peak_f32.peak_y, 0.15);
}

test "ICGN and FALM subpixel recovery on manufactured speckle" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const true_u: f64 = 0.65;
    const true_v: f64 = -0.45;
    var ref_img = try makeSyntheticSpeckle(allocator, 128, 128, 0.0, 0.0);
    defer felix.deinitImage(allocator, &ref_img);
    var def_img = try makeSyntheticSpeckle(allocator, 128, 128, true_u, true_v);
    defer felix.deinitImage(allocator, &def_img);

    var roi_mask = try felix.initRectRoiMask(allocator, 128, 128, 16, 16, 16, 16);
    defer felix.deinitRoiMask(allocator, &roi_mask);

    const imgs = [_]felix.Image{ ref_img, def_img };
    const seeds = [_]felix.SeedPoint{.{ .x = 64, .y = 64 }};
    const optimizers = [_]felix.OptimizerKind{ .icgn, .falm };

    for (optimizers) |opt_kind| {
        const conf = felix.Config{
            .subset_size = 21,
            .subset_step = 15,
            .max_disp = 16,
            .optimizer = opt_kind,
            .shape_func = .affine,
            .corr_crit = .znssd,
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .reliability,
            .image_filter_kernel = 1,
            .num_threads = 1,
            .seeds = &seeds,
        };
        var res = try felix.correlate2dImages(allocator, io, &imgs, roi_mask.mask, conf);
        defer felix.deinitDicResults(allocator, &res);

        try std.testing.expect(res.num_ss > 0);
        for (0..res.num_ss) |ii| {
            try std.testing.expectApproxEqAbs(true_u, res.u[ii], 1e-3);
            try std.testing.expectApproxEqAbs(true_v, res.v[ii], 1e-3);
            try std.testing.expect(res.cost[ii] > 0.999);
        }
    }
}

test "Incremental reference update conditions match pyvale test_incremental.py" {
    const allocator = std.testing.allocator;

    var res = try results.ResultArrays.init(allocator, 2, 6);
    defer res.deinit(allocator);

    res.niter[0] = 4;
    res.niter[1] = 4;
    res.cost[0] = 0.5;
    res.cost[1] = 0.5;
    try std.testing.expect(!correlate.shouldUpdateRef(1, &res, .image, 1.0));
    try std.testing.expect(correlate.shouldUpdateRef(2, &res, .image, 1.0));
    try std.testing.expect(correlate.shouldUpdateRef(3, &res, .image, 2.0));

    res.cost[0] = 0.4;
    res.cost[1] = 0.6;
    try std.testing.expect(correlate.shouldUpdateRef(2, &res, .cost, 0.6));
    try std.testing.expect(!correlate.shouldUpdateRef(2, &res, .cost, 0.5));
    try std.testing.expect(!correlate.shouldUpdateRef(2, &res, .cost, 0.4));

    res.niter[0] = 4;
    res.niter[1] = 6;
    try std.testing.expect(correlate.shouldUpdateRef(2, &res, .iter, 4.9));
    try std.testing.expect(!correlate.shouldUpdateRef(2, &res, .iter, 5.0));
}

test "Config validation rejects invalid incremental update values" {
    const mask: [64 * 64]bool = @splat(true);
    const bad_cases = [_]struct { cond: felix.IncrementalCond, val: f64 }{
        .{ .cond = .image, .val = 0.0 },
        .{ .cond = .image, .val = -1.0 },
        .{ .cond = .image, .val = 1.5 },
        .{ .cond = .cost, .val = std.math.nan(f64) },
        .{ .cond = .iter, .val = std.math.inf(f64) },
    };
    for (bad_cases) |tc| {
        const conf = felix.Config{
            .max_disp = 8,
            .incremental_cond = tc.cond,
            .incremental_val = tc.val,
        };
        try std.testing.expectError(
            error.InvalidIncrementalValue,
            config.validateConfig(conf, 64, 64, &mask),
        );
    }
}
