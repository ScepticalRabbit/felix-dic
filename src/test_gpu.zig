// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const felix = @import("felix");
const felix_hip = @import("felix_hip");

const F = felix_hip.F;

const Ex04Meta = struct {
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

fn evalSyntheticTexture(xx: f64, yy: f64) f64 {
    return 128.0 +
        35.0 * @sin(xx * 0.27 + yy * 0.13) +
        25.0 * @cos(xx * 0.19 - yy * 0.31) +
        20.0 * @sin(xx * 0.43 - yy * 0.23) * @cos(xx * 0.11 + yy * 0.37) +
        15.0 * @sin(xx * 0.61 + yy * 0.53);
}

fn makeSyntheticPair(
    allocator: std.mem.Allocator,
    width: usize,
    height: usize,
    shift_u: f64,
    shift_v: f64,
) ![2]felix.Image {
    const num_px = width * height;
    const ref_buf = try allocator.alloc(f64, num_px);
    const def_buf = allocator.alloc(f64, num_px) catch |err| {
        allocator.free(ref_buf);
        return err;
    };

    for (0..height) |yy| {
        const yf: f64 = @floatFromInt(yy);
        for (0..width) |xx| {
            const xf: f64 = @floatFromInt(xx);
            const idx = yy * width + xx;
            ref_buf[idx] = evalSyntheticTexture(xf, yf);
            def_buf[idx] = evalSyntheticTexture(xf - shift_u, yf - shift_v);
        }
    }

    return .{
        .{ .width = width, .height = height, .data = .{ .f64 = ref_buf } },
        .{ .width = width, .height = height, .data = .{ .f64 = def_buf } },
    };
}

const ParityStats = struct {
    num_ss: usize = 0,
    cpu_valid: usize = 0,
    gpu_valid: usize = 0,
    both_valid: usize = 0,
    max_du: f64 = 0.0,
    max_dv: f64 = 0.0,
    mean_du: f64 = 0.0,
    mean_dv: f64 = 0.0,
    max_dcost: f64 = 0.0,
};

fn compareDicResults(cpu: *const felix.DicResults, gpu: *const felix.DicResults) ParityStats {
    var stats = ParityStats{ .num_ss = cpu.num_ss };
    var sum_du: f64 = 0.0;
    var sum_dv: f64 = 0.0;
    for (0..cpu.num_ss) |ii| {
        const cv = std.math.isFinite(cpu.u[ii]) and std.math.isFinite(cpu.v[ii]);
        const gv = std.math.isFinite(gpu.u[ii]) and std.math.isFinite(gpu.v[ii]);
        if (cv) stats.cpu_valid += 1;
        if (gv) stats.gpu_valid += 1;
        if (cv and gv) {
            stats.both_valid += 1;
            const du = @abs(cpu.u[ii] - gpu.u[ii]);
            const dv = @abs(cpu.v[ii] - gpu.v[ii]);
            const dc = @abs(cpu.cost[ii] - gpu.cost[ii]);
            sum_du += du;
            sum_dv += dv;
            if (du > stats.max_du) stats.max_du = du;
            if (dv > stats.max_dv) stats.max_dv = dv;
            if (dc > stats.max_dcost) stats.max_dcost = dc;
        }
    }
    if (stats.both_valid > 0) {
        const denom: f64 = @floatFromInt(stats.both_valid);
        stats.mean_du = sum_du / denom;
        stats.mean_dv = sum_dv / denom;
    }
    return stats;
}

test "hip_smoke_add" {
    const allocator = std.testing.allocator;
    const count: usize = 1024;
    const lhs = try allocator.alloc(F, count);
    defer allocator.free(lhs);
    const rhs = try allocator.alloc(F, count);
    defer allocator.free(rhs);
    const out = try allocator.alloc(F, count);
    defer allocator.free(out);

    for (0..count) |ii| {
        lhs[ii] = @as(F, @floatFromInt(ii)) * 0.5;
        rhs[ii] = @as(F, @floatFromInt(ii)) * 1.25 + 1.0;
    }

    try felix_hip.smokeAdd(lhs, rhs, out);

    const tol: F = if (F == f32) 1e-5 else 1e-12;
    for (0..count) |ii| {
        try std.testing.expectApproxEqAbs(lhs[ii] + rhs[ii], out[ii], tol);
    }
}

test "hip_smoke_fft_roundtrip" {
    const allocator = std.testing.allocator;
    const rows: usize = 32;
    const cols: usize = 32;
    const count = rows * cols;
    const input = try allocator.alloc(F, count);
    defer allocator.free(input);
    const out = try allocator.alloc(F, count);
    defer allocator.free(out);

    for (0..rows) |yy| {
        for (0..cols) |xx| {
            const idx = yy * cols + xx;
            const angle = @as(F, @floatFromInt(xx + 2 * yy)) * 0.1;
            input[idx] = @sin(angle) + 0.5 * @cos(angle * 2.0);
        }
    }

    try felix_hip.smokeFftRoundtrip(rows, cols, input, out);

    const scale: F = 1.0 / @as(F, @floatFromInt(count));
    const tol: F = if (F == f32) 1e-4 else 1e-10;
    for (0..count) |ii| {
        try std.testing.expectApproxEqAbs(input[ii], out[ii] * scale, tol);
    }
}

test "hip_bspline_prefilter_parity" {
    const allocator = std.testing.allocator;
    const width: usize = 64;
    const height: usize = 48;
    const padded_w = width + 4;
    const padded_h = height + 4;

    const img_f = try allocator.alloc(F, width * height);
    defer allocator.free(img_f);
    const img_f64 = try allocator.alloc(f64, width * height);
    defer allocator.free(img_f64);

    for (0..height) |yy| {
        for (0..width) |xx| {
            const idx = yy * width + xx;
            const val = 100.0 + 40.0 * @sin(@as(f64, @floatFromInt(xx)) * 0.2) *
                @cos(@as(f64, @floatFromInt(yy)) * 0.15);
            img_f64[idx] = val;
            img_f[idx] = @floatCast(val);
        }
    }

    const gpu_coeff = try allocator.alloc(F, padded_w * padded_h);
    defer allocator.free(gpu_coeff);
    try felix_hip.bsplinePrefilter(width, height, img_f, gpu_coeff);

    const cpu_coeff = try allocator.alloc(f64, padded_w * padded_h);
    defer allocator.free(cpu_coeff);
    for (0..padded_h) |yy| {
        const sy: usize = @intCast(
            std.math.clamp(@as(isize, @intCast(yy)) - 2, 0, @as(isize, @intCast(height - 1))),
        );
        for (0..padded_w) |xx| {
            const sx: usize = @intCast(
                std.math.clamp(@as(isize, @intCast(xx)) - 2, 0, @as(isize, @intCast(width - 1))),
            );
            cpu_coeff[yy * padded_w + xx] = img_f64[sy * width + sx];
        }
    }
    const pole: f64 = @sqrt(3.0) - 2.0;
    const lambda: f64 = (1.0 - pole) * (1.0 - 1.0 / pole);
    const end_scale: f64 = pole / (pole * pole - 1.0);
    for (0..padded_h) |yy| {
        const row = cpu_coeff[yy * padded_w .. (yy + 1) * padded_w];
        for (row) |*val| {
            val.* *= lambda;
        }
        for (1..padded_w) |xx| {
            row[xx] += pole * row[xx - 1];
        }
        row[padded_w - 1] *= end_scale;
        var xx: usize = padded_w - 2;
        while (true) : (xx -= 1) {
            row[xx] = pole * (row[xx + 1] - row[xx]);
            if (xx == 0) break;
        }
    }
    for (0..padded_w) |xx| {
        for (0..padded_h) |yy| {
            cpu_coeff[yy * padded_w + xx] *= lambda;
        }
        for (1..padded_h) |yy| {
            cpu_coeff[yy * padded_w + xx] += pole * cpu_coeff[(yy - 1) * padded_w + xx];
        }
        cpu_coeff[(padded_h - 1) * padded_w + xx] *= end_scale;
        var yy: usize = padded_h - 2;
        while (true) : (yy -= 1) {
            cpu_coeff[yy * padded_w + xx] = pole *
                (cpu_coeff[(yy + 1) * padded_w + xx] - cpu_coeff[yy * padded_w + xx]);
            if (yy == 0) break;
        }
    }

    const tol: f64 = if (F == f32) 1e-3 else 1e-11;
    for (0..(padded_w * padded_h)) |ii| {
        const gpu_v: f64 = @floatCast(gpu_coeff[ii]);
        try std.testing.expectApproxEqAbs(cpu_coeff[ii], gpu_v, tol);
    }
}

test "hip_synthetic_rigid_raster_and_repair_parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const width: usize = 160;
    const height: usize = 160;
    const shift_u: f64 = 3.4;
    const shift_v: f64 = -2.2;

    var imgs = try makeSyntheticPair(allocator, width, height, shift_u, shift_v);
    defer felix.deinitImage(allocator, &imgs[0]);
    defer felix.deinitImage(allocator, &imgs[1]);

    var roi = try felix.initRectRoiMask(allocator, width, height, 20, 20, 20, 20);
    defer felix.deinitRoiMask(allocator, &roi);

    const base_conf = felix.Config{
        .subset_size = 17,
        .subset_step = 8,
        .max_disp = 10,
        .corr_crit = .znssd,
        .shape_func = .affine,
        .optimizer = .icgn,
        .interp_routine = .bspline,
        .seed_strategy = .fft_multi_win,
        .image_filter_kernel = 1,
        .fft_precision = if (F == f32) .f32 else .f64,
    };

    var cpu_raster_conf = base_conf;
    cpu_raster_conf.corr_strategy = .raster;
    var cpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, cpu_raster_conf);
    defer felix.deinitDicResults(allocator, &cpu_res);

    var gpu_raster_conf = base_conf;
    gpu_raster_conf.corr_strategy = .raster_gpu;
    var gpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, gpu_raster_conf);
    defer felix.deinitDicResults(allocator, &gpu_res);

    const stats = compareDicResults(&cpu_res, &gpu_res);
    std.debug.print(
        "\n[test-gpu {s}] synthetic rigid raster: num_ss={d}, cpu_valid={d}, gpu_valid={d}, " ++
            "both={d}, mean_du={e:.3}, mean_dv={e:.3}, max_du={e:.3}, max_dv={e:.3}\n",
        .{
            @typeName(F),
            stats.num_ss,
            stats.cpu_valid,
            stats.gpu_valid,
            stats.both_valid,
            stats.mean_du,
            stats.mean_dv,
            stats.max_du,
            stats.max_dv,
        },
    );
    try std.testing.expect(stats.both_valid > 0);
    try std.testing.expectEqual(stats.cpu_valid, stats.gpu_valid);

    // IC-GN stopping precision is 1e-3; allow 1e-4 (f64) / 1e-3 (f32) max diff.
    const tol_disp: f64 = if (F == f32) 1e-3 else 1e-4;
    const tol_gt: f64 = if (F == f32) 5e-3 else 5e-3;
    try std.testing.expect(stats.max_du < tol_disp);
    try std.testing.expect(stats.max_dv < tol_disp);
    for (0..gpu_res.num_ss) |ii| {
        if (std.math.isFinite(gpu_res.u[ii])) {
            try std.testing.expectApproxEqAbs(shift_u, gpu_res.u[ii], tol_gt);
            try std.testing.expectApproxEqAbs(shift_v, gpu_res.v[ii], tol_gt);
        }
    }

    var gpu_repair_conf = base_conf;
    gpu_repair_conf.corr_strategy = .raster_repair_gpu;
    var gpu_rep = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, gpu_repair_conf);
    defer felix.deinitDicResults(allocator, &gpu_rep);

    const rep_stats = compareDicResults(&cpu_res, &gpu_rep);
    try std.testing.expectEqual(stats.cpu_valid, rep_stats.gpu_valid);
    try std.testing.expect(rep_stats.max_du < tol_disp);
    try std.testing.expect(rep_stats.max_dv < tol_disp);
}

test "hip_dic_challenge_raster_and_repair_parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const meta_bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        "data/examples/ex04_dic_challenge/meta.json",
        allocator,
        .limited(1024 * 1024),
    );
    defer allocator.free(meta_bytes);

    const parsed = try std.json.parseFromSlice(Ex04Meta, allocator, meta_bytes, .{});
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
    const base_conf = felix.Config{
        .subset_size = meta.subset_size,
        .subset_step = meta.subset_step,
        .max_disp = meta.max_displacement,
        .corr_crit = .znssd,
        .shape_func = .affine,
        .optimizer = .icgn,
        .interp_routine = .bspline,
        .seed_strategy = .fft_multi_win,
        .fft_precision = if (F == f32) .f32 else .f64,
    };

    var cpu_r_conf = base_conf;
    cpu_r_conf.corr_strategy = .raster;
    var cpu_r = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, cpu_r_conf);
    defer felix.deinitDicResults(allocator, &cpu_r);

    var gpu_r_conf = base_conf;
    gpu_r_conf.corr_strategy = .raster_gpu;
    var gpu_r = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, gpu_r_conf);
    defer felix.deinitDicResults(allocator, &gpu_r);

    const r_stats = compareDicResults(&cpu_r, &gpu_r);
    std.debug.print(
        "\n[test-gpu {s}] DIC Challenge raster: num_ss={d}, cpu_valid={d}, gpu_valid={d}, " ++
            "both={d}, mean_du={e:.3}, mean_dv={e:.3}, max_du={e:.3}, max_dv={e:.3}\n",
        .{
            @typeName(F),
            r_stats.num_ss,
            r_stats.cpu_valid,
            r_stats.gpu_valid,
            r_stats.both_valid,
            r_stats.mean_du,
            r_stats.mean_dv,
            r_stats.max_du,
            r_stats.max_dv,
        },
    );

    const mean_tol: f64 = if (F == f32) 2e-3 else 1e-4;
    try std.testing.expect(r_stats.both_valid > 0);
    try std.testing.expect(r_stats.mean_du < mean_tol);
    try std.testing.expect(r_stats.mean_dv < mean_tol);

    // Compare .raster_repair (CPU) vs .raster_repair_gpu (GPU).
    // Note: CPU .raster_repair uses OptimizerSimd (which currently uses f64 unless F==f32).
    var cpu_rep_conf = base_conf;
    cpu_rep_conf.corr_strategy = .raster_repair;
    var cpu_rep = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, cpu_rep_conf);
    defer felix.deinitDicResults(allocator, &cpu_rep);

    var gpu_rep_conf = base_conf;
    gpu_rep_conf.corr_strategy = .raster_repair_gpu;
    var gpu_rep = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, gpu_rep_conf);
    defer felix.deinitDicResults(allocator, &gpu_rep);

    const rep_stats = compareDicResults(&cpu_rep, &gpu_rep);
    std.debug.print(
        "[test-gpu {s}] DIC Challenge raster_repair: num_ss={d}, cpu_valid={d}, gpu_valid={d}, " ++
            "both={d}, mean_du={e:.3}, mean_dv={e:.3}, max_du={e:.3}, max_dv={e:.3}\n",
        .{
            @typeName(F),
            rep_stats.num_ss,
            rep_stats.cpu_valid,
            rep_stats.gpu_valid,
            rep_stats.both_valid,
            rep_stats.mean_du,
            rep_stats.mean_dv,
            rep_stats.max_du,
            rep_stats.max_dv,
        },
    );

    try std.testing.expect(rep_stats.both_valid > 0);
    try std.testing.expect(rep_stats.gpu_valid >= r_stats.gpu_valid);
    try std.testing.expect(rep_stats.mean_du < mean_tol);
    try std.testing.expect(rep_stats.mean_dv < mean_tol);
}

test "hip_sparse_repair_wave_recovery" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const width: usize = 160;
    const height: usize = 160;
    const num_px = width * height;
    const ref_buf = try allocator.alloc(f64, num_px);
    const def_buf = allocator.alloc(f64, num_px) catch |err| {
        allocator.free(ref_buf);
        return err;
    };

    // Smooth displacement ramp: small on left (converges in raster), large on right
    // (exceeds max_disp=4 so raster fails and sparse repair must recover via wavefronts).
    for (0..height) |yy| {
        const yf: f64 = @floatFromInt(yy);
        for (0..width) |xx| {
            const xf: f64 = @floatFromInt(xx);
            const idx = yy * width + xx;
            ref_buf[idx] = evalSyntheticTexture(xf, yf);
            // Invert u(x_ref) = 0.08 * x_ref => x_def = 1.08 * x_ref => x_ref = x_def / 1.08
            const x_ref = xf / 1.08;
            def_buf[idx] = evalSyntheticTexture(x_ref, yf);
        }
    }
    var imgs = [2]felix.Image{
        .{ .width = width, .height = height, .data = .{ .f64 = ref_buf } },
        .{ .width = width, .height = height, .data = .{ .f64 = def_buf } },
    };
    defer felix.deinitImage(allocator, &imgs[0]);
    defer felix.deinitImage(allocator, &imgs[1]);

    var roi = try felix.initRectRoiMask(allocator, width, height, 20, 30, 20, 20);
    defer felix.deinitRoiMask(allocator, &roi);

    const base_conf = felix.Config{
        .subset_size = 17,
        .subset_step = 8,
        .max_disp = 4,
        .corr_crit = .znssd,
        .shape_func = .affine,
        .optimizer = .icgn,
        .interp_routine = .bspline,
        .seed_strategy = .fft_multi_win,
        .image_filter_kernel = 1,
        .fft_precision = if (F == f32) .f32 else .f64,
    };

    var gpu_r_conf = base_conf;
    gpu_r_conf.corr_strategy = .raster_gpu;
    var gpu_r = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, gpu_r_conf);
    defer felix.deinitDicResults(allocator, &gpu_r);

    var gpu_rep_conf = base_conf;
    gpu_rep_conf.corr_strategy = .raster_repair_gpu;
    var gpu_rep = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, gpu_rep_conf);
    defer felix.deinitDicResults(allocator, &gpu_rep);

    var cpu_rep_conf = base_conf;
    cpu_rep_conf.corr_strategy = .raster_repair;
    var cpu_rep = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, cpu_rep_conf);
    defer felix.deinitDicResults(allocator, &cpu_rep);

    var r_valid: usize = 0;
    for (0..gpu_r.num_ss) |ii| {
        if (std.math.isFinite(gpu_r.u[ii])) r_valid += 1;
    }
    const rep_stats = compareDicResults(&cpu_rep, &gpu_rep);
    std.debug.print(
        "[test-gpu {s}] sparse repair wave: num_ss={d}, raster_valid={d}, " ++
            "repair_gpu_valid={d}, repair_cpu_valid={d}, mean_du={e:.3}, mean_dv={e:.3}\n",
        .{
            @typeName(F),
            gpu_r.num_ss,
            r_valid,
            rep_stats.gpu_valid,
            rep_stats.cpu_valid,
            rep_stats.mean_du,
            rep_stats.mean_dv,
        },
    );
    try std.testing.expect(r_valid < gpu_r.num_ss);
    try std.testing.expect(rep_stats.gpu_valid > r_valid);
    try std.testing.expectEqual(rep_stats.cpu_valid, rep_stats.gpu_valid);
    // CPU .raster_repair uses OptimizerSimd (absolute xtol) vs GPU relative xtol,
    // both with stopping precision 1e-3.
    const tol: f64 = if (F == f32) 2e-3 else 1e-3;
    try std.testing.expect(rep_stats.mean_du < tol);
    try std.testing.expect(rep_stats.mean_dv < tol);
}
