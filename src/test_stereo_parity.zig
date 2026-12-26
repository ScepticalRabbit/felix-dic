// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
// Lifted 3D stereo DIC tests from pyvale/tests/dic/test_dic.py (commit 679ec2db)

const std = @import("std");
const felix = @import("felix");

const StereoTestMeta = struct {
    rigid_ref0: []const u8,
    rigid_ref1: []const u8,
    rigid_def0_small: []const []const u8,
    rigid_def1_small: []const []const u8,
    calib_hole: []const u8,
    calib_rigid: []const u8,
};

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

// Frame 0 is the reference stereo reconstruction (0.0), frames 1..4 are def_small.
const U_GT_STEREO = [_]f64{ 0.0, 0.0, 0.4, 0.8, 1.0 };
const SEED = [_]felix.SeedPoint{.{ .x = 50, .y = 200 }};
const OPTIMIZERS = [_]felix.OptimizerKind{ .falm, .icgn };

fn loadStereoMeta(
    allocator: std.mem.Allocator,
    io: std.Io,
) !std.json.Parsed(StereoTestMeta) {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "data/tests/stereo_meta.json",
        allocator,
        .limited(1024 * 1024),
    );
    defer allocator.free(bytes);
    return std.json.parseFromSlice(StereoTestMeta, allocator, bytes, .{
        .allocate = .alloc_always,
    });
}

fn buildCamPaths(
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

fn validateStereoRigid(
    res: *const felix.DicResults,
    gt: []const f64,
    atol_px: f64,
    atol_mm: f64,
) !void {
    try std.testing.expectEqual(gt.len, res.num_frames);
    try std.testing.expect(res.num_ss > 0);
    try std.testing.expect(res.stereo);

    const u_mm_all = res.u_mm.?;
    const v_mm_all = res.v_mm.?;

    for (0..res.num_frames) |ff| {
        const off = ff * res.num_ss;
        const exp_u_px = gt[ff];
        const exp_v_px = -gt[ff];
        const exp_u_mm = -0.01 * gt[ff];
        const exp_v_mm = 0.01 * gt[ff];

        for (0..res.num_ss) |ss| {
            const du_px = @abs(res.u[off + ss] - exp_u_px);
            const dv_px = @abs(res.v[off + ss] - exp_v_px);
            const du_mm = @abs(u_mm_all[off + ss] - exp_u_mm);
            const dv_mm = @abs(v_mm_all[off + ss] - exp_v_mm);

            if (du_px > atol_px or dv_px > atol_px or
                du_mm > atol_mm or dv_mm > atol_mm or
                std.math.isNan(du_px) or std.math.isNan(du_mm))
            {
                std.debug.print(
                    "Stereo mismatch frame {d} ss {d}: " ++
                        "u_px={d:.6} (exp {d:.4}), v_px={d:.6} (exp {d:.4}), " ++
                        "u_mm={d:.6} (exp {d:.5}), v_mm={d:.6} (exp {d:.5})\n",
                    .{
                        ff,
                        ss,
                        res.u[off + ss],
                        exp_u_px,
                        res.v[off + ss],
                        exp_v_px,
                        u_mm_all[off + ss],
                        exp_u_mm,
                        v_mm_all[off + ss],
                        exp_v_mm,
                    },
                );
                return error.TestExpectedApproxEqAbs;
            }
        }
    }
}

fn makeBaseStereoConf(
    shape_fn: felix.ShapeFunc,
    optimizer: felix.OptimizerKind,
    incremental: bool,
) felix.Config {
    return .{
        .subset_size = 31,
        .subset_step = 15,
        .max_disp = 60,
        .corr_crit = .znssd,
        .shape_func = shape_fn,
        .seed_strategy = .fft_multi_win,
        .corr_strategy = .reliability,
        .optimizer = optimizer,
        .image_filter_kernel = 1,
        .incremental_cond = if (incremental) .image else .off,
        .incremental_val = if (incremental) 1.0 else 0.0,
        .seeds = &SEED,
        .num_threads = 1,
    };
}

test "stereo: test_3d_rg_znssd_affine (FALM and ICGN)" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const parsed = try loadStereoMeta(allocator, io);
    defer parsed.deinit();
    const meta = parsed.value;

    const calib = try felix.loadCalibFile(allocator, io, meta.calib_hole, ',');
    const paths0 = try buildCamPaths(allocator, meta.rigid_ref0, meta.rigid_def0_small);
    defer allocator.free(paths0);
    const paths1 = try buildCamPaths(allocator, meta.rigid_ref1, meta.rigid_def1_small);
    defer allocator.free(paths1);

    var ref0_img = try felix.readTiff(allocator, meta.rigid_ref0);
    defer felix.deinitImage(allocator, &ref0_img);
    var roi = try felix.initRectRoiMask(
        allocator,
        ref0_img.width,
        ref0_img.height,
        5,
        100,
        5,
        100,
    );
    defer felix.deinitRoiMask(allocator, &roi);

    for (OPTIMIZERS) |opt| {
        const conf = makeBaseStereoConf(.affine, opt, false);
        var res = try felix.correlate3dFiles(
            allocator,
            io,
            paths0,
            paths1,
            roi.mask,
            calib,
            conf,
        );
        defer felix.deinitDicResults(allocator, &res);
        try validateStereoRigid(&res, &U_GT_STEREO, 0.01, 0.0001);
    }
}

test "stereo: test_3d_rg_znssd_affine_incremental (FALM and ICGN)" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const parsed = try loadStereoMeta(allocator, io);
    defer parsed.deinit();
    const meta = parsed.value;

    const calib = try felix.loadCalibFile(allocator, io, meta.calib_hole, ',');
    const paths0 = try buildCamPaths(allocator, meta.rigid_ref0, meta.rigid_def0_small);
    defer allocator.free(paths0);
    const paths1 = try buildCamPaths(allocator, meta.rigid_ref1, meta.rigid_def1_small);
    defer allocator.free(paths1);

    var ref0_img = try felix.readTiff(allocator, meta.rigid_ref0);
    defer felix.deinitImage(allocator, &ref0_img);
    var roi = try felix.initRectRoiMask(
        allocator,
        ref0_img.width,
        ref0_img.height,
        5,
        100,
        5,
        100,
    );
    defer felix.deinitRoiMask(allocator, &roi);

    for (OPTIMIZERS) |opt| {
        const conf = makeBaseStereoConf(.affine, opt, true);
        var res = try felix.correlate3dFiles(
            allocator,
            io,
            paths0,
            paths1,
            roi.mask,
            calib,
            conf,
        );
        defer felix.deinitDicResults(allocator, &res);
        try validateStereoRigid(&res, &U_GT_STEREO, 0.01, 0.0001);
    }
}

test "stereo: test_3d_rg_znssd_quad (FALM and ICGN)" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const parsed = try loadStereoMeta(allocator, io);
    defer parsed.deinit();
    const meta = parsed.value;

    const calib = try felix.loadCalibFile(allocator, io, meta.calib_hole, ',');
    const paths0 = try buildCamPaths(allocator, meta.rigid_ref0, meta.rigid_def0_small);
    defer allocator.free(paths0);
    const paths1 = try buildCamPaths(allocator, meta.rigid_ref1, meta.rigid_def1_small);
    defer allocator.free(paths1);

    var ref0_img = try felix.readTiff(allocator, meta.rigid_ref0);
    defer felix.deinitImage(allocator, &ref0_img);
    var roi = try felix.initRectRoiMask(
        allocator,
        ref0_img.width,
        ref0_img.height,
        5,
        100,
        5,
        100,
    );
    defer felix.deinitRoiMask(allocator, &roi);

    for (OPTIMIZERS) |opt| {
        const conf = makeBaseStereoConf(.quad, opt, false);
        var res = try felix.correlate3dFiles(
            allocator,
            io,
            paths0,
            paths1,
            roi.mask,
            calib,
            conf,
        );
        defer felix.deinitDicResults(allocator, &res);
        try validateStereoRigid(&res, &U_GT_STEREO, 0.01, 0.0005);
    }
}

test "stereo: test_f64_stereo_support (in-memory images, FALM and ICGN)" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const parsed = try loadStereoMeta(allocator, io);
    defer parsed.deinit();
    const meta = parsed.value;

    const calib = try felix.loadCalibFile(allocator, io, meta.calib_hole, ',');
    const paths0 = try buildCamPaths(allocator, meta.rigid_ref0, meta.rigid_def0_small);
    defer allocator.free(paths0);
    const paths1 = try buildCamPaths(allocator, meta.rigid_ref1, meta.rigid_def1_small);
    defer allocator.free(paths1);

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

    var roi = try felix.initRectRoiMask(
        allocator,
        imgs0[0].width,
        imgs0[0].height,
        5,
        100,
        5,
        100,
    );
    defer felix.deinitRoiMask(allocator, &roi);

    for (OPTIMIZERS) |opt| {
        const conf = makeBaseStereoConf(.affine, opt, false);
        var res = try felix.correlate3dImages(
            allocator,
            io,
            imgs0,
            imgs1,
            roi.mask,
            calib,
            conf,
        );
        defer felix.deinitDicResults(allocator, &res);
        try validateStereoRigid(&res, &U_GT_STEREO, 0.01, 0.0001);
    }
}

test "stereo: ex09 plate-with-hole 3D DIC to 3D strain end-to-end" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "data/examples/ex09_stereo_platehole/meta.json",
        allocator,
        .limited(1024 * 1024),
    );
    defer allocator.free(bytes);

    const parsed = try std.json.parseFromSlice(Ex09Meta, allocator, bytes, .{
        .allocate = .alloc_always,
    });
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

    const seeds = [_]felix.SeedPoint{.{ .x = meta.seed[0], .y = meta.seed[1] }};

    // Run ref + last frame (frame 10) for a fast end-to-end stereo -> 3D strain check.
    const paths0 = [_][]const u8{ meta.ref0, meta.def0[meta.def0.len - 1] };
    const paths1 = [_][]const u8{ meta.ref1, meta.def1[meta.def1.len - 1] };

    const dic_conf = felix.Config{
        .subset_size = meta.subset_size,
        .subset_step = meta.subset_step,
        .max_disp = meta.max_displacement,
        .corr_crit = .znssd,
        .shape_func = .affine,
        .seed_strategy = .fft_multi_win,
        .corr_strategy = .reliability,
        .optimizer = .icgn,
        .seeds = &seeds,
        .num_threads = 4,
    };

    var dic_res = try felix.correlate3dFiles(
        allocator,
        io,
        &paths0,
        &paths1,
        roi.mask,
        calib,
        dic_conf,
    );
    defer felix.deinitDicResults(allocator, &dic_res);

    try std.testing.expectEqual(@as(usize, 2), dic_res.num_frames);

    var strain_res = try felix.calculateStrain3dFromDic(
        allocator,
        io,
        &dic_res,
        .{
            .window_size = 5,
            .poly_order = .q9,
            .form = .almansi,
            .partial_window = 1.0,
            .num_threads = 4,
        },
        &.{},
    );
    defer felix.deinitStrainResults(allocator, &strain_res);

    // Frame 0 (ref) should have zero strain on all valid windows.
    var valid_ref: usize = 0;
    for (0..strain_res.nwindows) |ii| {
        if (strain_res.valid_window[ii] != 0) {
            valid_ref += 1;
            const exx = strain_res.strain[4 * ii + 0];
            const eyy = strain_res.strain[4 * ii + 3];
            try std.testing.expectApproxEqAbs(@as(f64, 0.0), exx, 1e-10);
            try std.testing.expectApproxEqAbs(@as(f64, 0.0), eyy, 1e-10);
        }
    }
    try std.testing.expect(valid_ref > 5000);

    // Frame 1 (deformed frame 10) should have non-zero finite strains.
    const f1_off = strain_res.nwindows;
    var valid_def: usize = 0;
    var max_abs_eyy: f64 = 0.0;
    for (0..strain_res.nwindows) |ii| {
        const idx = f1_off + ii;
        if (strain_res.valid_window[idx] != 0) {
            const eyy = strain_res.strain[4 * idx + 3];
            valid_def += 1;
            max_abs_eyy = @max(max_abs_eyy, @abs(eyy));
        }
    }
    try std.testing.expect(valid_def > 5000);
    try std.testing.expect(max_abs_eyy > 1e-4);
}
