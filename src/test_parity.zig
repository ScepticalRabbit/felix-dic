// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
// Lifted 2D DIC test suite from pyvale/tests/dic/test_dic.py (commit 679ec2db)

const std = @import("std");
const felix = @import("felix");

const TestMeta = struct {
    rigid_ref: []const u8,
    rigid_def_small: []const []const u8,
    rigid_def_25px: []const u8,
    rigid_def_50px: []const u8,
    hydro_ref: []const u8,
    hydro_def: []const []const u8,
};

const U_GT = [_]f64{ 0.0, 0.4, 0.8, 1.0 };
const SEED = [_]felix.SeedPoint{.{ .x = 50, .y = 200 }};
const OPTIMIZERS = [_]felix.OptimizerKind{ .falm, .icgn };

fn loadTestMeta(
    allocator: std.mem.Allocator,
    io: std.Io,
) !std.json.Parsed(TestMeta) {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "data/tests/meta.json",
        allocator,
        .limited(1024 * 1024),
    );
    defer allocator.free(bytes);
    return std.json.parseFromSlice(TestMeta, allocator, bytes, .{
        .allocate = .alloc_always,
    });
}

fn buildPaths(
    allocator: std.mem.Allocator,
    ref_path: []const u8,
    def_paths: []const []const u8,
) ![][]const u8 {
    const paths = try allocator.alloc([]const u8, 1 + def_paths.len);
    paths[0] = ref_path;
    for (def_paths, 0..) |dp, ii| {
        paths[1 + ii] = dp;
    }
    return paths;
}

fn validateRigid(res: *const felix.DicResults, gt: []const f64, atol: f64) !void {
    try std.testing.expectEqual(gt.len, res.num_frames);
    try std.testing.expect(res.num_ss > 0);
    for (0..res.num_frames) |ff| {
        const off = ff * res.num_ss;
        const expected_u = gt[ff];
        const expected_v = -gt[ff];
        for (0..res.num_ss) |ii| {
            try std.testing.expectApproxEqAbs(expected_u, res.u[off + ii], atol);
            try std.testing.expectApproxEqAbs(expected_v, res.v[off + ii], atol);
        }
    }
}

fn validateHydro(res: *const felix.DicResults, gt: []const f64, atol: f64) !void {
    try std.testing.expectEqual(gt.len, res.num_frames);
    try std.testing.expect(res.num_ss > 0);
    const cx: f64 = 249.0 / 2.0;
    const cy: f64 = 399.0 / 2.0;
    const width: f64 = 999.0;
    const height: f64 = 1499.0;

    for (0..res.num_frames) |ff| {
        const off = ff * res.num_ss;
        const edge_disp = gt[ff];
        for (0..res.num_ss) |ii| {
            const xx: f64 = @floatFromInt(res.ss_x[ii]);
            const yy: f64 = @floatFromInt(res.ss_y[ii]);
            const u_gt = 2.0 * edge_disp * (xx - cx) / width;
            const v_gt = 2.0 * edge_disp * (yy - cy) / height;
            try std.testing.expectApproxEqAbs(u_gt, res.u[off + ii], atol);
            try std.testing.expectApproxEqAbs(v_gt, res.v[off + ii], atol);
        }
    }
}

fn makeRandomImage(
    comptime T: type,
    allocator: std.mem.Allocator,
    width: usize,
    height: usize,
    seed_val: u64,
) !felix.Image {
    var prng = std.Random.DefaultPrng.init(seed_val);
    const rng = prng.random();
    const buf = try allocator.alloc(T, width * height);
    for (buf) |*val| {
        val.* = @floatCast(rng.float(f64) * 200.0);
    }
    return felix.Image{
        .width = width,
        .height = height,
        .data = if (T == f32) .{ .f32 = buf } else .{ .f64 = buf },
    };
}

fn rollImage(
    comptime T: type,
    allocator: std.mem.Allocator,
    src: felix.Image,
    shift_x: isize,
    shift_y: isize,
) !felix.Image {
    const src_slice = if (T == f32) src.data.f32 else src.data.f64;
    const dst_slice = try allocator.alloc(T, src.width * src.height);
    const w_i: isize = @intCast(src.width);
    const h_i: isize = @intCast(src.height);

    for (0..src.height) |yy| {
        const dst_y: usize = @intCast(@mod(@as(isize, @intCast(yy)) + shift_y, h_i));
        for (0..src.width) |xx| {
            const dst_x: usize = @intCast(@mod(@as(isize, @intCast(xx)) + shift_x, w_i));
            dst_slice[dst_y * src.width + dst_x] = src_slice[yy * src.width + xx];
        }
    }
    return felix.Image{
        .width = src.width,
        .height = src.height,
        .data = if (T == f32) .{ .f32 = dst_slice } else .{ .f64 = dst_slice },
    };
}

test "test_2d_ssd_rigid" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const parsed = try loadTestMeta(allocator, io);
    defer parsed.deinit();
    const meta = parsed.value;

    var ref_img = try felix.readTiff(allocator, meta.rigid_ref);
    const width = ref_img.width;
    const height = ref_img.height;
    felix.deinitImage(allocator, &ref_img);

    var roi = try felix.initRectRoiMask(allocator, width, height, 5, 100, 5, 100);
    defer felix.deinitRoiMask(allocator, &roi);
    const paths = try buildPaths(allocator, meta.rigid_ref, meta.rigid_def_small);
    defer allocator.free(paths);

    for (OPTIMIZERS) |opt_kind| {
        var res = try felix.correlate2dFiles(allocator, io, paths, roi.mask, .{
            .subset_size = 31,
            .subset_step = 15,
            .max_disp = 60,
            .corr_crit = .ssd,
            .shape_func = .affine,
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .reliability,
            .image_filter_kernel = 1,
            .optimizer = opt_kind,
            .num_threads = 1,
            .seeds = &SEED,
        });
        defer felix.deinitDicResults(allocator, &res);
        try validateRigid(&res, &U_GT, 0.01);
    }
}

test "test_2d_nssd_scaled_and_znssd_scaled_offset_rigid" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const parsed = try loadTestMeta(allocator, io);
    defer parsed.deinit();
    const meta = parsed.value;

    var ref_img = try felix.readTiff(allocator, meta.rigid_ref);
    defer felix.deinitImage(allocator, &ref_img);
    var def_img = try felix.readTiff(allocator, meta.rigid_def_small[2]);
    defer felix.deinitImage(allocator, &def_img);

    const num_px = ref_img.width * ref_img.height;
    const scaled_u8 = try allocator.alloc(u8, num_px);
    const scaled_off_u8 = try allocator.alloc(u8, num_px);
    for (0..num_px) |ii| {
        const px_x = ii % def_img.width;
        const px_y = ii / def_img.width;
        const val_f: f32 = @floatCast(felix.getPixelF64(def_img, px_x, px_y));
        scaled_u8[ii] = @intFromFloat(val_f * 0.5);
        scaled_off_u8[ii] = @intFromFloat(val_f * 0.5 + 50.0);
    }
    var def_scaled = felix.Image{
        .width = def_img.width,
        .height = def_img.height,
        .data = .{ .u8 = scaled_u8 },
    };
    defer felix.deinitImage(allocator, &def_scaled);
    var def_scaled_off = felix.Image{
        .width = def_img.width,
        .height = def_img.height,
        .data = .{ .u8 = scaled_off_u8 },
    };
    defer felix.deinitImage(allocator, &def_scaled_off);

    var roi = try felix.initRectRoiMask(
        allocator,
        ref_img.width,
        ref_img.height,
        5,
        100,
        5,
        100,
    );
    defer felix.deinitRoiMask(allocator, &roi);

    const imgs_nssd = [_]felix.Image{ ref_img, def_scaled };
    const imgs_znssd = [_]felix.Image{ ref_img, def_scaled_off };
    const gt = [_]f64{0.8};

    for (OPTIMIZERS) |opt_kind| {
        var res_nssd = try felix.correlate2dImages(allocator, io, &imgs_nssd, roi.mask, .{
            .subset_size = 31,
            .subset_step = 15,
            .max_disp = 60,
            .corr_crit = .nssd,
            .shape_func = .affine,
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .reliability,
            .image_filter_kernel = 1,
            .optimizer = opt_kind,
            .num_threads = 1,
            .seeds = &SEED,
        });
        defer felix.deinitDicResults(allocator, &res_nssd);
        try validateRigid(&res_nssd, &gt, 0.01);

        var res_znssd = try felix.correlate2dImages(allocator, io, &imgs_znssd, roi.mask, .{
            .subset_size = 31,
            .subset_step = 15,
            .max_disp = 60,
            .corr_crit = .znssd,
            .shape_func = .affine,
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .reliability,
            .image_filter_kernel = 1,
            .optimizer = opt_kind,
            .num_threads = 1,
            .seeds = &SEED,
        });
        defer felix.deinitDicResults(allocator, &res_znssd);
        try validateRigid(&res_znssd, &gt, 0.01);
    }
}

test "test_2d_raster_and_rg_variants" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const parsed = try loadTestMeta(allocator, io);
    defer parsed.deinit();
    const meta = parsed.value;

    var ref_img = try felix.readTiff(allocator, meta.rigid_ref);
    const width = ref_img.width;
    const height = ref_img.height;
    felix.deinitImage(allocator, &ref_img);

    var roi = try felix.initRectRoiMask(allocator, width, height, 5, 100, 5, 100);
    defer felix.deinitRoiMask(allocator, &roi);
    const paths = try buildPaths(allocator, meta.rigid_ref, meta.rigid_def_small);
    defer allocator.free(paths);

    const Case = struct {
        seed_strategy: felix.SeedStrategy,
        corr_strategy: felix.CorrStrategy,
        crit: felix.CorrCrit,
        shape: felix.ShapeFunc,
    };
    const cases = [_]Case{
        .{
            .seed_strategy = .fft_single_win,
            .corr_strategy = .raster,
            .crit = .znssd,
            .shape = .affine,
        },
        .{
            .seed_strategy = .fft_single_win,
            .corr_strategy = .raster,
            .crit = .znssd,
            .shape = .rigid,
        },
        .{
            .seed_strategy = .fft_single_win,
            .corr_strategy = .raster,
            .crit = .nssd,
            .shape = .affine,
        },
        .{
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .reliability,
            .crit = .znssd,
            .shape = .affine,
        },
        .{
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .reliability,
            .crit = .znssd,
            .shape = .quad,
        },
        .{
            .seed_strategy = .fft_single_win,
            .corr_strategy = .reliability,
            .crit = .znssd,
            .shape = .affine,
        },
    };

    for (cases) |tc| {
        for (OPTIMIZERS) |opt_kind| {
            var res = try felix.correlate2dFiles(allocator, io, paths, roi.mask, .{
                .subset_size = 31,
                .subset_step = 15,
                .max_disp = 60,
                .corr_crit = tc.crit,
                .shape_func = tc.shape,
                .seed_strategy = tc.seed_strategy,
                .corr_strategy = tc.corr_strategy,
                .image_filter_kernel = 1,
                .optimizer = opt_kind,
                .num_threads = 1,
                .seeds = &SEED,
            });
            defer felix.deinitDicResults(allocator, &res);
            try validateRigid(&res, &U_GT, 0.01);
        }
    }
}

test "test_2d_large_displacements_fft_methods" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const parsed = try loadTestMeta(allocator, io);
    defer parsed.deinit();
    const meta = parsed.value;

    var ref_img = try felix.readTiff(allocator, meta.rigid_ref);
    const width = ref_img.width;
    const height = ref_img.height;
    felix.deinitImage(allocator, &ref_img);

    var roi = try felix.initRectRoiMask(allocator, width, height, 5, 100, 5, 100);
    defer felix.deinitRoiMask(allocator, &roi);

    const paths = [_][]const u8{
        meta.rigid_ref,
        meta.rigid_def_25px,
        meta.rigid_def_50px,
    };
    const gt = [_]f64{ 25.0, 50.0 };

    // MULTIWINDOW (FFT-only, even subset_size=32)
    {
        var res = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, .{
            .subset_size = 32,
            .subset_step = 16,
            .max_disp = 100,
            .corr_crit = .znssd,
            .shape_func = .rigid,
            .corr_strategy = .fft_multi_win,
            .image_filter_kernel = 1,
            .num_threads = 1,
            .seeds = &SEED,
        });
        defer felix.deinitDicResults(allocator, &res);
        try validateRigid(&res, &gt, 0.01);
    }

    // MULTIWINDOW_RG & SINGLEWINDOW_RG
    const rg_seeds = [_]felix.SeedStrategy{ .fft_multi_win, .fft_single_win };
    for (rg_seeds) |seed_strat| {
        for (OPTIMIZERS) |opt_kind| {
            var res = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, .{
                .subset_size = 31,
                .subset_step = 15,
                .max_disp = 100,
                .corr_crit = .znssd,
                .shape_func = .rigid,
                .seed_strategy = seed_strat,
                .corr_strategy = .reliability,
                .image_filter_kernel = 1,
                .optimizer = opt_kind,
                .num_threads = 1,
                .seeds = &SEED,
            });
            defer felix.deinitDicResults(allocator, &res);
            try validateRigid(&res, &gt, 0.01);
        }
    }
}

test "test_2d_hydro_rg_znssd_affine_and_quad" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const parsed = try loadTestMeta(allocator, io);
    defer parsed.deinit();
    const meta = parsed.value;

    var ref_img = try felix.readTiff(allocator, meta.hydro_ref);
    const width = ref_img.width;
    const height = ref_img.height;
    felix.deinitImage(allocator, &ref_img);

    var roi = try felix.initRectRoiMask(allocator, width, height, 10, 10, 10, 10);
    defer felix.deinitRoiMask(allocator, &roi);
    const paths = try buildPaths(allocator, meta.hydro_ref, meta.hydro_def);
    defer allocator.free(paths);

    for (OPTIMIZERS) |opt_kind| {
        var res_aff = try felix.correlate2dFiles(allocator, io, paths, roi.mask, .{
            .subset_size = 21,
            .subset_step = 10,
            .max_disp = 2,
            .corr_crit = .znssd,
            .shape_func = .affine,
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .reliability,
            .image_filter_kernel = 1,
            .optimizer = opt_kind,
            .num_threads = 1,
            .seeds = &SEED,
        });
        defer felix.deinitDicResults(allocator, &res_aff);
        try validateHydro(&res_aff, &U_GT, 0.005);

        var res_quad = try felix.correlate2dFiles(allocator, io, paths, roi.mask, .{
            .subset_size = 21,
            .subset_step = 10,
            .max_disp = 2,
            .corr_crit = .znssd,
            .shape_func = .quad,
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .reliability,
            .image_filter_kernel = 1,
            .optimizer = opt_kind,
            .num_threads = 1,
            .seeds = &SEED,
        });
        defer felix.deinitDicResults(allocator, &res_quad);
        try validateHydro(&res_quad, &U_GT, 0.008);
    }
}

test "test_f32_and_f64_support_with_filter_and_fft" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const gt = [_]f64{1.0};

    var roi = try felix.initRectRoiMask(allocator, 400, 400, 10, 10, 10, 10);
    defer felix.deinitRoiMask(allocator, &roi);

    // f32 images
    var ref_f32 = try makeRandomImage(f32, allocator, 400, 400, 100);
    defer felix.deinitImage(allocator, &ref_f32);
    var def_f32 = try rollImage(f32, allocator, ref_f32, 1, -1);
    defer felix.deinitImage(allocator, &def_f32);
    const imgs_f32 = [_]felix.Image{ ref_f32, def_f32 };

    for (OPTIMIZERS) |opt_kind| {
        var res = try felix.correlate2dImages(allocator, io, &imgs_f32, roi.mask, .{
            .subset_size = 31,
            .subset_step = 15,
            .max_disp = 10,
            .image_filter_kernel = 1,
            .optimizer = opt_kind,
            .num_threads = 1,
            .seeds = &SEED,
        });
        defer felix.deinitDicResults(allocator, &res);
        try validateRigid(&res, &gt, 0.001);
    }

    // f64 images with filter (BSPLINE & HERMITE) and with FFT (F32 & F64)
    var ref_f64 = try makeRandomImage(f64, allocator, 400, 400, 100);
    defer felix.deinitImage(allocator, &ref_f64);
    var def_f64 = try rollImage(f64, allocator, ref_f64, 1, -1);
    defer felix.deinitImage(allocator, &def_f64);
    const imgs_f64 = [_]felix.Image{ ref_f64, def_f64 };

    const routines = [_]felix.InterpRoutine{ .bspline, .hermite };
    for (routines) |routine| {
        for (OPTIMIZERS) |opt_kind| {
            var res = try felix.correlate2dImages(allocator, io, &imgs_f64, roi.mask, .{
                .subset_size = 31,
                .subset_step = 15,
                .max_disp = 10,
                .interp_routine = routine,
                .seed_strategy = .fft_single_win,
                .corr_strategy = .raster,
                .image_filter_kernel = 5,
                .optimizer = opt_kind,
                .num_threads = 1,
                .seeds = &SEED,
            });
            defer felix.deinitDicResults(allocator, &res);
            try validateRigid(&res, &gt, 0.01);
        }
    }

    const prec_modes = [_]felix.PrecisionMode{
        .pure_f32,
        .pure_f64,
        .hybrid_fft_f32,
        .hybrid_solv_mixed,
    };
    for (prec_modes) |prec_mode| {
        for (OPTIMIZERS) |opt_kind| {
            var res = try felix.correlate2dImages(allocator, io, &imgs_f64, roi.mask, .{
                .subset_size = 31,
                .subset_step = 15,
                .max_disp = 10,
                .seed_strategy = .fft_multi_win,
                .corr_strategy = .reliability,
                .precision_mode = prec_mode,
                .image_filter_kernel = 1,
                .optimizer = opt_kind,
                .num_threads = 1,
                .seeds = &SEED,
            });
            defer felix.deinitDicResults(allocator, &res);
            try validateRigid(&res, &gt, 0.01);
        }
    }
}

test "test_2d_incremental_ref_updates" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const gt = [_]f64{ 1.0, 2.0, 3.0 };

    var roi = try felix.initRectRoiMask(allocator, 400, 400, 25, 25, 25, 25);
    defer felix.deinitRoiMask(allocator, &roi);
    const center_seed = [_]felix.SeedPoint{.{ .x = 200, .y = 200 }};

    var ref_img = try makeRandomImage(f64, allocator, 400, 400, 100);
    defer felix.deinitImage(allocator, &ref_img);
    var def1 = try rollImage(f64, allocator, ref_img, 1, -1);
    defer felix.deinitImage(allocator, &def1);
    var def2 = try rollImage(f64, allocator, ref_img, 2, -2);
    defer felix.deinitImage(allocator, &def2);
    var def3 = try rollImage(f64, allocator, ref_img, 3, -3);
    defer felix.deinitImage(allocator, &def3);
    const imgs = [_]felix.Image{ ref_img, def1, def2, def3 };

    const strategies = [_]felix.CorrStrategy{ .raster, .raster_repair, .reliability };
    const conds = [_]struct { cond: felix.IncrementalCond, val: f64 }{
        .{ .cond = .image, .val = 1.0 },
        .{ .cond = .image, .val = 2.0 },
        .{ .cond = .cost, .val = 0.0 },
        .{ .cond = .iter, .val = 1.0 },
    };
    for (strategies) |strat| {
        for (conds) |cc| {
            var res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, .{
                .subset_size = 31,
                .subset_step = 15,
                .max_disp = 10,
                .seed_strategy = .fft_multi_win,
                .corr_strategy = strat,
                .incremental_cond = cc.cond,
                .incremental_val = cc.val,
                .image_filter_kernel = 5,
                .num_threads = 1,
                .seeds = &center_seed,
            });
            defer felix.deinitDicResults(allocator, &res);
            try validateRigid(&res, &gt, 0.02);
        }
    }
}
