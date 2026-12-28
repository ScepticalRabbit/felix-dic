// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const felix = @import("felix");
const felix_hip = @import("felix_hip");

const ExampleMeta = struct {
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

const ParityStats = struct {
    total_entries: usize = 0,
    cpu_valid: usize = 0,
    gpu_valid: usize = 0,
    both_valid: usize = 0,
    max_du: f64 = 0.0,
    max_dv: f64 = 0.0,
    mean_du: f64 = 0.0,
    mean_dv: f64 = 0.0,
    max_dcost: f64 = 0.0,
    mean_dcost: f64 = 0.0,
};

fn loadExampleMeta(
    allocator: std.mem.Allocator,
    io: std.Io,
    meta_path: []const u8,
) !std.json.Parsed(ExampleMeta) {
    const meta_bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        meta_path,
        allocator,
        .limited(1024 * 1024),
    );
    defer allocator.free(meta_bytes);
    return std.json.parseFromSlice(ExampleMeta, allocator, meta_bytes, .{
        .allocate = .alloc_always,
    });
}

fn evalSyntheticTexture(coord_x: f64, coord_y: f64) f64 {
    return 128.0 +
        35.0 * @sin(coord_x * 0.27 + coord_y * 0.13) +
        25.0 * @cos(coord_x * 0.19 - coord_y * 0.31) +
        20.0 * @sin(coord_x * 0.43 - coord_y * 0.23) *
            @cos(coord_x * 0.11 + coord_y * 0.37) +
        15.0 * @sin(coord_x * 0.61 + coord_y * 0.53);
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

fn makeSyntheticAffinePair(
    allocator: std.mem.Allocator,
    width: usize,
    height: usize,
    shift_u: f64,
    shift_v: f64,
    du_dx: f64,
    du_dy: f64,
    dv_dx: f64,
    dv_dy: f64,
    intensity_scale: f64,
    intensity_offset: f64,
) ![2]felix.Image {
    const num_px = width * height;
    const ref_buf = try allocator.alloc(f64, num_px);
    const def_buf = allocator.alloc(f64, num_px) catch |err| {
        allocator.free(ref_buf);
        return err;
    };

    const cx: f64 = @as(f64, @floatFromInt(width)) * 0.5;
    const cy: f64 = @as(f64, @floatFromInt(height)) * 0.5;
    const a11 = 1.0 + du_dx;
    const a12 = du_dy;
    const a21 = dv_dx;
    const a22 = 1.0 + dv_dy;
    const det = a11 * a22 - a12 * a21;
    const inv11 = a22 / det;
    const inv12 = -a12 / det;
    const inv21 = -a21 / det;
    const inv22 = a11 / det;

    for (0..height) |yy| {
        const yf: f64 = @floatFromInt(yy);
        for (0..width) |xx| {
            const xf: f64 = @floatFromInt(xx);
            const idx = yy * width + xx;
            ref_buf[idx] = evalSyntheticTexture(xf, yf);

            const dx_def = (xf - cx) - shift_u;
            const dy_def = (yf - cy) - shift_v;
            const x_ref = cx + inv11 * dx_def + inv12 * dy_def;
            const y_ref = cy + inv21 * dx_def + inv22 * dy_def;
            const val = evalSyntheticTexture(x_ref, y_ref);
            def_buf[idx] = intensity_scale * val + intensity_offset;
        }
    }

    return .{
        .{ .width = width, .height = height, .data = .{ .f64 = ref_buf } },
        .{ .width = width, .height = height, .data = .{ .f64 = def_buf } },
    };
}

fn compareDicResults(
    cpu: *const felix.DicResults,
    gpu: *const felix.DicResults,
) ParityStats {
    std.debug.assert(cpu.num_frames == gpu.num_frames);
    std.debug.assert(cpu.num_ss == gpu.num_ss);
    const total = cpu.num_frames * cpu.num_ss;
    var stats = ParityStats{ .total_entries = total };
    var sum_du: f64 = 0.0;
    var sum_dv: f64 = 0.0;
    var sum_dcost: f64 = 0.0;

    for (0..total) |ii| {
        const cpu_ok = std.math.isFinite(cpu.u[ii]) and std.math.isFinite(cpu.v[ii]);
        const gpu_ok = std.math.isFinite(gpu.u[ii]) and std.math.isFinite(gpu.v[ii]);
        if (cpu_ok) {
            stats.cpu_valid += 1;
        }
        if (gpu_ok) {
            stats.gpu_valid += 1;
        }
        if (cpu_ok and gpu_ok) {
            stats.both_valid += 1;
            const du = @abs(cpu.u[ii] - gpu.u[ii]);
            const dv = @abs(cpu.v[ii] - gpu.v[ii]);
            const dcost = @abs(cpu.cost[ii] - gpu.cost[ii]);
            sum_du += du;
            sum_dv += dv;
            sum_dcost += dcost;
            if (du > stats.max_du) {
                stats.max_du = du;
            }
            if (dv > stats.max_dv) {
                stats.max_dv = dv;
            }
            if (dcost > stats.max_dcost) {
                stats.max_dcost = dcost;
            }
        }
    }

    if (stats.both_valid > 0) {
        const denom: f64 = @floatFromInt(stats.both_valid);
        stats.mean_du = sum_du / denom;
        stats.mean_dv = sum_dv / denom;
        stats.mean_dcost = sum_dcost / denom;
    }
    return stats;
}

fn printParityStats(label: []const u8, stats: ParityStats) void {
    std.debug.print(
        "[test-gpu] {s}: total={d}, cpu_valid={d}, gpu_valid={d}, both={d}, " ++
            "mean_du={e:.3}, mean_dv={e:.3}, max_du={e:.3}, max_dv={e:.3}, " ++
            "mean_dcost={e:.3}\n",
        .{
            label,
            stats.total_entries,
            stats.cpu_valid,
            stats.gpu_valid,
            stats.both_valid,
            stats.mean_du,
            stats.mean_dv,
            stats.max_du,
            stats.max_dv,
            stats.mean_dcost,
        },
    );
}

test "hip_smoke_add" {
    const allocator = std.testing.allocator;
    const count: usize = 1024;

    inline for (.{ f32, f64 }) |T| {
        const lhs = try allocator.alloc(T, count);
        defer allocator.free(lhs);
        const rhs = try allocator.alloc(T, count);
        defer allocator.free(rhs);
        const out = try allocator.alloc(T, count);
        defer allocator.free(out);

        for (0..count) |ii| {
            lhs[ii] = @as(T, @floatFromInt(ii)) * 0.5;
            rhs[ii] = @as(T, @floatFromInt(ii)) * 1.25 + 1.0;
        }

        try felix_hip.smokeAdd(T, lhs, rhs, out);

        const tol: T = if (T == f32) 1e-5 else 1e-12;
        for (0..count) |ii| {
            try std.testing.expectApproxEqAbs(lhs[ii] + rhs[ii], out[ii], tol);
        }
    }
}

test "hip_smoke_fft_roundtrip" {
    const allocator = std.testing.allocator;
    const rows: usize = 32;
    const cols: usize = 32;
    const count = rows * cols;

    inline for (.{ f32, f64 }) |T| {
        const input = try allocator.alloc(T, count);
        defer allocator.free(input);
        const out = try allocator.alloc(T, count);
        defer allocator.free(out);

        for (0..rows) |yy| {
            for (0..cols) |xx| {
                const idx = yy * cols + xx;
                const angle = @as(T, @floatFromInt(xx + 2 * yy)) * 0.1;
                input[idx] = @sin(angle) + 0.5 * @cos(angle * 2.0);
            }
        }

        try felix_hip.smokeFftRoundtrip(T, rows, cols, input, out);

        const scale: T = 1.0 / @as(T, @floatFromInt(count));
        const tol: T = if (T == f32) 1e-4 else 1e-10;
        for (0..count) |ii| {
            try std.testing.expectApproxEqAbs(input[ii], out[ii] * scale, tol);
        }
    }
}

test "hip_bspline_prefilter_parity" {
    const allocator = std.testing.allocator;
    const width: usize = 64;
    const height: usize = 48;
    const padded_w = width + 4;
    const padded_h = height + 4;

    const img_f64 = try allocator.alloc(f64, width * height);
    defer allocator.free(img_f64);

    for (0..height) |yy| {
        for (0..width) |xx| {
            const idx = yy * width + xx;
            img_f64[idx] = 100.0 + 40.0 * @sin(@as(f64, @floatFromInt(xx)) * 0.2) *
                @cos(@as(f64, @floatFromInt(yy)) * 0.15);
        }
    }

    const cpu_coeff = try allocator.alloc(f64, padded_w * padded_h);
    defer allocator.free(cpu_coeff);
    for (0..padded_h) |yy| {
        const clamped_y = std.math.clamp(
            @as(isize, @intCast(yy)) - 2,
            0,
            @as(isize, @intCast(height - 1)),
        );
        const src_y: usize = @intCast(clamped_y);
        for (0..padded_w) |xx| {
            const clamped_x = std.math.clamp(
                @as(isize, @intCast(xx)) - 2,
                0,
                @as(isize, @intCast(width - 1)),
            );
            const src_x: usize = @intCast(clamped_x);
            cpu_coeff[yy * padded_w + xx] = img_f64[src_y * width + src_x];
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
            if (xx == 0) {
                break;
            }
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
            if (yy == 0) {
                break;
            }
        }
    }

    inline for (.{ f32, f64 }) |T| {
        const img_t = try allocator.alloc(T, width * height);
        defer allocator.free(img_t);
        for (0..(width * height)) |ii| {
            img_t[ii] = @floatCast(img_f64[ii]);
        }
        const gpu_coeff = try allocator.alloc(T, padded_w * padded_h);
        defer allocator.free(gpu_coeff);
        try felix_hip.bsplinePrefilter(T, width, height, img_t, gpu_coeff);

        const tol: f64 = if (T == f32) 1e-3 else 1e-11;
        for (0..(padded_w * padded_h)) |ii| {
            const gpu_val: f64 = @floatCast(gpu_coeff[ii]);
            try std.testing.expectApproxEqAbs(cpu_coeff[ii], gpu_val, tol);
        }
    }
}

test "hip_gaussian_filter_parity" {
    const allocator = std.testing.allocator;
    const width: usize = 64;
    const height: usize = 48;
    const num_px = width * height;

    const img_raw = try allocator.alloc(f64, num_px);
    defer allocator.free(img_raw);
    for (0..height) |yy| {
        for (0..width) |xx| {
            const idx = yy * width + xx;
            img_raw[idx] = 100.0 + 45.0 * @sin(@as(f64, @floatFromInt(xx)) * 0.25) *
                @cos(@as(f64, @floatFromInt(yy)) * 0.18);
        }
    }

    const cases = [_]struct { ksize: i32, sigma: f64 }{
        .{ .ksize = 5, .sigma = 1.0 },
        .{ .ksize = 7, .sigma = 1.5 },
    };

    for (cases) |case| {
        const ksize: usize = @intCast(case.ksize);
        const radius: isize = @intCast(ksize / 2);
        const denom: f64 = 2.0 * case.sigma * case.sigma;
        const kern = try allocator.alloc(f64, ksize);
        defer allocator.free(kern);
        var wsum: f64 = 0.0;
        var kk: isize = -radius;
        while (kk <= radius) : (kk += 1) {
            const k_sq: f64 = @floatFromInt(kk * kk);
            const wt = @exp(-k_sq / denom);
            kern[@intCast(kk + radius)] = wt;
            wsum += wt;
        }
        for (kern) |*wt| {
            wt.* /= wsum;
        }

        const tmp_buf = try allocator.alloc(f64, num_px);
        defer allocator.free(tmp_buf);
        const cpu_buf = try allocator.alloc(f64, num_px);
        defer allocator.free(cpu_buf);

        const max_x: isize = @intCast(width - 1);
        for (0..height) |yy| {
            for (0..width) |xx| {
                var acc: f64 = 0.0;
                const xx_i: isize = @intCast(xx);
                var tap: isize = -radius;
                while (tap <= radius) : (tap += 1) {
                    const cx: usize = @intCast(std.math.clamp(xx_i + tap, 0, max_x));
                    acc += img_raw[yy * width + cx] * kern[@intCast(tap + radius)];
                }
                tmp_buf[yy * width + xx] = acc;
            }
        }
        const max_y: isize = @intCast(height - 1);
        for (0..height) |yy| {
            for (0..width) |xx| {
                var acc: f64 = 0.0;
                const yy_i: isize = @intCast(yy);
                var tap: isize = -radius;
                while (tap <= radius) : (tap += 1) {
                    const cy: usize = @intCast(std.math.clamp(yy_i + tap, 0, max_y));
                    acc += tmp_buf[cy * width + xx] * kern[@intCast(tap + radius)];
                }
                cpu_buf[yy * width + xx] = acc;
            }
        }

        inline for (.{ f32, f64 }) |T| {
            const img_in = try allocator.alloc(T, num_px);
            defer allocator.free(img_in);
            for (0..num_px) |ii| {
                img_in[ii] = @floatCast(img_raw[ii]);
            }
            const img_out = try allocator.alloc(T, num_px);
            defer allocator.free(img_out);

            try felix_hip.gaussianFilter(
                T,
                width,
                height,
                case.ksize,
                case.sigma,
                img_in,
                img_out,
            );

            const tol: f64 = if (T == f32) 1e-4 else 1e-12;
            for (0..num_px) |ii| {
                const gpu_val: f64 = @floatCast(img_out[ii]);
                try std.testing.expectApproxEqAbs(cpu_buf[ii], gpu_val, tol);
            }
        }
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
        .precision_mode = .pure_f64,
    };

    var cpu_raster_conf = base_conf;
    cpu_raster_conf.corr_strategy = .raster;
    var cpu_res = try felix.correlate2dImages(
        allocator,
        io,
        &imgs,
        roi.mask,
        cpu_raster_conf,
    );
    defer felix.deinitDicResults(allocator, &cpu_res);

    var gpu_raster_conf = base_conf;
    gpu_raster_conf.corr_strategy = .raster_gpu;
    var gpu_res = try felix.correlate2dImages(
        allocator,
        io,
        &imgs,
        roi.mask,
        gpu_raster_conf,
    );
    defer felix.deinitDicResults(allocator, &gpu_res);

    const stats = compareDicResults(&cpu_res, &gpu_res);
    printParityStats("synthetic rigid raster", stats);
    try std.testing.expect(stats.both_valid > 0);
    try std.testing.expectEqual(stats.cpu_valid, stats.gpu_valid);

    const tol_disp: f64 = 1e-4;
    const tol_gt: f64 = 5e-3;
    try std.testing.expect(stats.max_du < tol_disp);
    try std.testing.expect(stats.max_dv < tol_disp);
    try std.testing.expect(stats.max_dcost < tol_disp);
    for (0..gpu_res.num_ss) |ii| {
        if (std.math.isFinite(gpu_res.u[ii])) {
            try std.testing.expectApproxEqAbs(shift_u, gpu_res.u[ii], tol_gt);
            try std.testing.expectApproxEqAbs(shift_v, gpu_res.v[ii], tol_gt);
        }
    }

    var gpu_repair_conf = base_conf;
    gpu_repair_conf.corr_strategy = .raster_repair_gpu;
    var gpu_rep = try felix.correlate2dImages(
        allocator,
        io,
        &imgs,
        roi.mask,
        gpu_repair_conf,
    );
    defer felix.deinitDicResults(allocator, &gpu_rep);

    const rep_stats = compareDicResults(&cpu_res, &gpu_rep);
    try std.testing.expectEqual(stats.cpu_valid, rep_stats.gpu_valid);
    try std.testing.expect(rep_stats.max_du < tol_disp);
    try std.testing.expect(rep_stats.max_dv < tol_disp);
}

test "hip_synthetic_affine_intensity_and_filter_parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const width: usize = 160;
    const height: usize = 160;
    const shift_u: f64 = 2.3;
    const shift_v: f64 = -1.7;
    const du_dx: f64 = 0.03;
    const du_dy: f64 = -0.02;
    const dv_dx: f64 = 0.015;
    const dv_dy: f64 = -0.025;

    var imgs = try makeSyntheticAffinePair(
        allocator,
        width,
        height,
        shift_u,
        shift_v,
        du_dx,
        du_dy,
        dv_dx,
        dv_dy,
        0.75,
        28.0,
    );
    defer felix.deinitImage(allocator, &imgs[0]);
    defer felix.deinitImage(allocator, &imgs[1]);

    var roi = try felix.initRectRoiMask(allocator, width, height, 24, 24, 24, 24);
    defer felix.deinitRoiMask(allocator, &roi);

    const Case = struct {
        label: []const u8,
        filter_kernel: i32,
        fft_filter: bool,
    };
    const cases = [_]Case{
        .{ .label = "affine+znssd raw+fft_filter=on", .filter_kernel = 1, .fft_filter = true },
        .{
            .label = "affine+znssd gauss5+fft_filter=off",
            .filter_kernel = 5,
            .fft_filter = false,
        },
    };

    const tol_disp: f64 = 2e-4;
    const tol_cost: f64 = 1e-4;

    for (cases) |tc| {
        const base_conf = felix.Config{
            .subset_size = 21,
            .subset_step = 10,
            .max_disp = 12,
            .corr_crit = .znssd,
            .shape_func = .affine,
            .optimizer = .icgn,
            .interp_routine = .bspline,
            .seed_strategy = .fft_multi_win,
            .image_filter_kernel = tc.filter_kernel,
            .image_filter_sigma = 1.0,
            .precision_mode = .pure_f64,
            .multiwindow = .{ .fft_filter = tc.fft_filter },
        };

        var cpu_conf = base_conf;
        cpu_conf.corr_strategy = .raster;
        var cpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, cpu_conf);
        defer felix.deinitDicResults(allocator, &cpu_res);

        var gpu_conf = base_conf;
        gpu_conf.corr_strategy = .raster_gpu;
        var gpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, gpu_conf);
        defer felix.deinitDicResults(allocator, &gpu_res);

        const stats = compareDicResults(&cpu_res, &gpu_res);
        printParityStats(tc.label, stats);
        try std.testing.expect(stats.both_valid > 0);
        try std.testing.expectEqual(stats.cpu_valid, stats.gpu_valid);
        try std.testing.expect(stats.max_du < tol_disp);
        try std.testing.expect(stats.max_dv < tol_disp);
        try std.testing.expect(stats.max_dcost < tol_cost);
    }
}

test "hip_synthetic_out_of_frame_and_chunking_parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const width: usize = 140;
    const height: usize = 140;
    const shift_u: f64 = 12.5;
    const shift_v: f64 = -8.25;

    var imgs = try makeSyntheticPair(allocator, width, height, shift_u, shift_v);
    defer felix.deinitImage(allocator, &imgs[0]);
    defer felix.deinitImage(allocator, &imgs[1]);

    // Thin border so subsets near the right/top edge deform out of frame.
    var roi = try felix.initRectRoiMask(allocator, width, height, 6, 6, 6, 6);
    defer felix.deinitRoiMask(allocator, &roi);

    const policies = [_]felix.OutOfFramePolicy{
        .none,
        .skip_centre,
        .skip_full_subset,
    };
    const mean_tol: f64 = 2e-4;

    for (policies) |policy| {
        const base_conf = felix.Config{
            .subset_size = 17,
            .subset_step = 8,
            .max_disp = 16,
            .corr_crit = .znssd,
            .shape_func = .affine,
            .optimizer = .icgn,
            .interp_routine = .bspline,
            .seed_strategy = .fft_multi_win,
            .out_of_frame = policy,
            .image_filter_kernel = 1,
            .precision_mode = .pure_f64,
        };

        var cpu_conf = base_conf;
        cpu_conf.corr_strategy = .raster;
        var cpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, cpu_conf);
        defer felix.deinitDicResults(allocator, &cpu_res);

        var gpu_auto_conf = base_conf;
        gpu_auto_conf.corr_strategy = .raster_gpu;
        gpu_auto_conf.gpu_chunking = .auto;
        var gpu_auto = try felix.correlate2dImages(
            allocator,
            io,
            &imgs,
            roi.mask,
            gpu_auto_conf,
        );
        defer felix.deinitDicResults(allocator, &gpu_auto);

        const stats = compareDicResults(&cpu_res, &gpu_auto);
        printParityStats(@tagName(policy), stats);
        try std.testing.expect(stats.both_valid > 0);
        try std.testing.expect(stats.mean_du < mean_tol);
        try std.testing.expect(stats.mean_dv < mean_tol);

        if (policy == .skip_centre) {
            var gpu_off_conf = gpu_auto_conf;
            gpu_off_conf.gpu_chunking = .off;
            var gpu_off = try felix.correlate2dImages(
                allocator,
                io,
                &imgs,
                roi.mask,
                gpu_off_conf,
            );
            defer felix.deinitDicResults(allocator, &gpu_off);

            const chunk_stats = compareDicResults(&gpu_auto, &gpu_off);
            try std.testing.expectEqual(chunk_stats.cpu_valid, chunk_stats.gpu_valid);
            try std.testing.expect(chunk_stats.max_du < 1e-12);
            try std.testing.expect(chunk_stats.max_dv < 1e-12);
        }
    }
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
        .precision_mode = .pure_f64,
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
        if (std.math.isFinite(gpu_r.u[ii])) {
            r_valid += 1;
        }
    }
    const rep_stats = compareDicResults(&cpu_rep, &gpu_rep);
    printParityStats("sparse repair wave", rep_stats);
    try std.testing.expect(r_valid < gpu_r.num_ss);
    try std.testing.expect(rep_stats.gpu_valid > r_valid);
    try std.testing.expectEqual(rep_stats.cpu_valid, rep_stats.gpu_valid);
    const tol: f64 = 1e-3;
    try std.testing.expect(rep_stats.mean_du < tol);
    try std.testing.expect(rep_stats.mean_dv < tol);
}

test "hip_plate_with_hole_multiframe_raster_and_repair_parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const parsed = try loadExampleMeta(
        allocator,
        io,
        "data/examples/ex02_plate_with_hole/meta.json",
    );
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

    // Exercise reference caching + multi-frame VRAM workspace across zero and peak load.
    const paths = [_][]const u8{
        meta.ref,
        meta.def[0],
        meta.def[meta.def.len - 1],
    };

    const base_conf = felix.Config{
        .subset_size = meta.subset_size,
        .subset_step = meta.subset_step,
        .max_disp = meta.max_displacement,
        .corr_crit = .znssd,
        .shape_func = .affine,
        .optimizer = .icgn,
        .interp_routine = .bspline,
        .seed_strategy = .fft_multi_win,
        .precision_mode = .pure_f64,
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
    printParityStats("plate_with_hole (2 frames) raster", r_stats);

    const mean_tol: f64 = 2e-4;
    const cost_tol: f64 = 1e-4;
    try std.testing.expectEqual(@as(usize, 2), gpu_r.num_frames);
    try std.testing.expect(r_stats.both_valid > 0);
    try std.testing.expect(r_stats.mean_du < mean_tol);
    try std.testing.expect(r_stats.mean_dv < mean_tol);
    try std.testing.expect(r_stats.mean_dcost < cost_tol);

    var cpu_rep_conf = base_conf;
    cpu_rep_conf.corr_strategy = .raster_repair;
    var cpu_rep = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, cpu_rep_conf);
    defer felix.deinitDicResults(allocator, &cpu_rep);

    var gpu_rep_conf = base_conf;
    gpu_rep_conf.corr_strategy = .raster_repair_gpu;
    var gpu_rep = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, gpu_rep_conf);
    defer felix.deinitDicResults(allocator, &gpu_rep);

    const rep_stats = compareDicResults(&cpu_rep, &gpu_rep);
    printParityStats("plate_with_hole (2 frames) raster_repair", rep_stats);
    try std.testing.expect(rep_stats.both_valid > 0);
    try std.testing.expect(rep_stats.gpu_valid >= r_stats.gpu_valid);
    try std.testing.expect(rep_stats.mean_du < mean_tol);
    try std.testing.expect(rep_stats.mean_dv < mean_tol);
    try std.testing.expect(rep_stats.mean_dcost < cost_tol);
}

test "hip_plate_with_hole_temporal_seeding_and_partial_subset_parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const parsed = try loadExampleMeta(
        allocator,
        io,
        "data/examples/ex02_plate_with_hole/meta.json",
    );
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

    const paths = [_][]const u8{
        meta.ref,
        meta.def[0],
        meta.def[5],
        meta.def[meta.def.len - 1],
    };

    const base_conf = felix.Config{
        .subset_size = meta.subset_size,
        .subset_step = meta.subset_step,
        .partial_subset = 0.7,
        .max_disp = meta.max_displacement,
        .corr_crit = .znssd,
        .shape_func = .affine,
        .optimizer = .icgn,
        .interp_routine = .bspline,
        .seed_strategy = .fft_multi_win_then_prev_frame,
        .precision_mode = .pure_f64,
    };

    var cpu_conf = base_conf;
    cpu_conf.corr_strategy = .raster_repair;
    var cpu_res = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, cpu_conf);
    defer felix.deinitDicResults(allocator, &cpu_res);

    var gpu_conf = base_conf;
    gpu_conf.corr_strategy = .raster_repair_gpu;
    var gpu_res = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, gpu_conf);
    defer felix.deinitDicResults(allocator, &gpu_res);

    const stats = compareDicResults(&cpu_res, &gpu_res);
    printParityStats("plate_with_hole temporal+partial=0.7", stats);
    const mean_tol: f64 = 2e-4;
    try std.testing.expectEqual(@as(usize, 3), gpu_res.num_frames);
    try std.testing.expect(stats.both_valid > 0);
    try std.testing.expect(stats.mean_du < mean_tol);
    try std.testing.expect(stats.mean_dv < mean_tol);
}

test "hip_dic_challenge_raster_and_repair_parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const parsed = try loadExampleMeta(
        allocator,
        io,
        "data/examples/ex04_dic_challenge/meta.json",
    );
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
        .precision_mode = .pure_f64,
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
    printParityStats("DIC Challenge 2.0 raster", r_stats);

    const mean_tol: f64 = 1e-4;
    const cost_tol: f64 = 1e-4;
    try std.testing.expect(r_stats.both_valid > 0);
    try std.testing.expect(r_stats.mean_du < mean_tol);
    try std.testing.expect(r_stats.mean_dv < mean_tol);
    try std.testing.expect(r_stats.mean_dcost < cost_tol);

    var cpu_rep_conf = base_conf;
    cpu_rep_conf.corr_strategy = .raster_repair;
    var cpu_rep = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, cpu_rep_conf);
    defer felix.deinitDicResults(allocator, &cpu_rep);

    var gpu_rep_conf = base_conf;
    gpu_rep_conf.corr_strategy = .raster_repair_gpu;
    var gpu_rep = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, gpu_rep_conf);
    defer felix.deinitDicResults(allocator, &gpu_rep);

    const rep_stats = compareDicResults(&cpu_rep, &gpu_rep);
    printParityStats("DIC Challenge 2.0 raster_repair", rep_stats);
    try std.testing.expect(rep_stats.both_valid > 0);
    try std.testing.expect(rep_stats.gpu_valid >= r_stats.gpu_valid);
    try std.testing.expect(rep_stats.mean_du < mean_tol);
    try std.testing.expect(rep_stats.mean_dv < mean_tol);
    try std.testing.expect(rep_stats.mean_dcost < cost_tol);
}

test "hip_all_precision_modes_synthetic_equivalence" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const width: usize = 160;
    const height: usize = 160;
    const shift_u: f64 = 2.3;
    const shift_v: f64 = -1.7;

    var imgs = try makeSyntheticAffinePair(
        allocator,
        width,
        height,
        shift_u,
        shift_v,
        0.03,
        -0.02,
        0.015,
        -0.025,
        0.8,
        20.0,
    );
    defer felix.deinitImage(allocator, &imgs[0]);
    defer felix.deinitImage(allocator, &imgs[1]);

    var roi = try felix.initRectRoiMask(allocator, width, height, 24, 24, 24, 24);
    defer felix.deinitRoiMask(allocator, &roi);

    const modes = [_]felix.PrecisionMode{
        .pure_f32,
        .pure_f64,
        .hybrid_fft_f32,
        .hybrid_solv_mixed,
    };

    for (modes) |mode| {
        const base_conf = felix.Config{
            .subset_size = 21,
            .subset_step = 10,
            .max_disp = 12,
            .corr_crit = .znssd,
            .shape_func = .affine,
            .optimizer = .icgn,
            .interp_routine = .bspline,
            .seed_strategy = .fft_multi_win,
            .image_filter_kernel = 1,
            .precision_mode = mode,
        };

        var cpu_conf = base_conf;
        cpu_conf.corr_strategy = .raster;
        var cpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, cpu_conf);
        defer felix.deinitDicResults(allocator, &cpu_res);

        var gpu_conf = base_conf;
        gpu_conf.corr_strategy = .raster_gpu;
        var gpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, gpu_conf);
        defer felix.deinitDicResults(allocator, &gpu_res);

        const stats = compareDicResults(&cpu_res, &gpu_res);
        var label_buf: [128]u8 = undefined;
        const label = std.fmt.bufPrint(
            &label_buf,
            "synthetic affine {s}",
            .{@tagName(mode)},
        ) catch "synthetic affine";
        printParityStats(label, stats);

        const tol_disp: f64 = if (mode == .pure_f32) 2e-3 else 5e-4;
        const tol_cost: f64 = if (mode == .pure_f32) 1e-3 else 5e-4;
        try std.testing.expect(stats.both_valid > 0);
        try std.testing.expectEqual(stats.cpu_valid, stats.gpu_valid);
        try std.testing.expect(stats.max_du < tol_disp);
        try std.testing.expect(stats.max_dv < tol_disp);
        try std.testing.expect(stats.max_dcost < tol_cost);
    }
}

test "hip_all_precision_modes_dic_challenge_equivalence" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const parsed = try loadExampleMeta(
        allocator,
        io,
        "data/examples/ex04_dic_challenge/meta.json",
    );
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
    const modes = [_]felix.PrecisionMode{
        .pure_f32,
        .pure_f64,
        .hybrid_fft_f32,
        .hybrid_solv_mixed,
    };

    for (modes) |mode| {
        const base_conf = felix.Config{
            .subset_size = meta.subset_size,
            .subset_step = meta.subset_step,
            .max_disp = meta.max_displacement,
            .corr_crit = .znssd,
            .shape_func = .affine,
            .optimizer = .icgn,
            .interp_routine = .bspline,
            .seed_strategy = .fft_multi_win,
            .precision_mode = mode,
        };

        var cpu_conf = base_conf;
        cpu_conf.corr_strategy = .raster_repair;
        var cpu_res = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, cpu_conf);
        defer felix.deinitDicResults(allocator, &cpu_res);

        var gpu_conf = base_conf;
        gpu_conf.corr_strategy = .raster_repair_gpu;
        var gpu_res = try felix.correlate2dFiles(allocator, io, &paths, roi.mask, gpu_conf);
        defer felix.deinitDicResults(allocator, &gpu_res);

        const stats = compareDicResults(&cpu_res, &gpu_res);
        var label_buf: [128]u8 = undefined;
        const label = std.fmt.bufPrint(
            &label_buf,
            "DIC Challenge 2.0 {s}",
            .{@tagName(mode)},
        ) catch "DIC Challenge 2.0";
        printParityStats(label, stats);

        const mean_tol: f64 = if (mode == .pure_f32) 2e-3 else 2e-4;
        const cost_tol: f64 = if (mode == .pure_f32) 1e-3 else 2e-4;
        try std.testing.expect(stats.both_valid > 0);
        try std.testing.expect(stats.mean_du < mean_tol);
        try std.testing.expect(stats.mean_dv < mean_tol);
        try std.testing.expect(stats.mean_dcost < cost_tol);
    }
}

test "hip_hermite_cubic_parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const width: usize = 160;
    const height: usize = 160;
    const shift_u: f64 = 2.3;
    const shift_v: f64 = -1.7;
    const du_dx: f64 = 0.025;
    const du_dy: f64 = -0.015;
    const dv_dx: f64 = 0.012;
    const dv_dy: f64 = -0.02;

    var imgs = try makeSyntheticAffinePair(
        allocator,
        width,
        height,
        shift_u,
        shift_v,
        du_dx,
        du_dy,
        dv_dx,
        dv_dy,
        1.15,
        10.0,
    );
    defer felix.deinitImage(allocator, &imgs[0]);
    defer felix.deinitImage(allocator, &imgs[1]);

    var roi = try felix.initRectRoiMask(allocator, width, height, 28, 28, 28, 28);
    defer felix.deinitRoiMask(allocator, &roi);

    const modes = [_]felix.PrecisionMode{ .pure_f64, .pure_f32 };
    for (modes) |mode| {
        const cpu_conf = felix.Config{
            .subset_size = 21,
            .subset_step = 10,
            .max_disp = 16,
            .corr_crit = .znssd,
            .shape_func = .affine,
            .optimizer = .icgn,
            .interp_routine = .hermite,
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .raster,
            .image_filter_kernel = 1,
            .precision_mode = mode,
            .num_threads = 2,
        };
        var gpu_conf = cpu_conf;
        gpu_conf.corr_strategy = .raster_gpu;

        var cpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, cpu_conf);
        defer felix.deinitDicResults(allocator, &cpu_res);
        var gpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, gpu_conf);
        defer felix.deinitDicResults(allocator, &gpu_res);

        const stats = compareDicResults(&cpu_res, &gpu_res);
        var label_buf: [128]u8 = undefined;
        const label = std.fmt.bufPrint(
            &label_buf,
            "hermite affine {s}",
            .{@tagName(mode)},
        ) catch "hermite affine";
        printParityStats(label, stats);

        try std.testing.expectEqual(stats.total_entries, stats.cpu_valid);
        try std.testing.expectEqual(stats.total_entries, stats.gpu_valid);
        const tol: f64 = if (mode == .pure_f32) 1e-4 else 1e-5;
        try std.testing.expect(stats.max_du < tol);
        try std.testing.expect(stats.max_dv < tol);
        try std.testing.expect(stats.max_dcost < tol);
    }
}

test "hip_single_window_fft_parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const width: usize = 160;
    const height: usize = 144;
    var imgs = try makeSyntheticPair(allocator, width, height, 6.25, -4.5);
    defer felix.deinitImage(allocator, &imgs[0]);
    defer felix.deinitImage(allocator, &imgs[1]);

    var roi = try felix.initRectRoiMask(allocator, width, height, 28, 28, 28, 28);
    defer felix.deinitRoiMask(allocator, &roi);

    const cpu_conf = felix.Config{
        .subset_size = 21,
        .subset_step = 10,
        .max_disp = 16,
        .corr_crit = .znssd,
        .shape_func = .affine,
        .optimizer = .icgn,
        .interp_routine = .bspline,
        .seed_strategy = .fft_single_win,
        .corr_strategy = .raster,
        .image_filter_kernel = 1,
        .precision_mode = .pure_f64,
        .num_threads = 2,
    };

    var cpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, cpu_conf);
    defer felix.deinitDicResults(allocator, &cpu_res);

    const strategies = [_]felix.CorrStrategy{ .raster_gpu, .raster_repair_gpu };
    for (strategies) |strat| {
        var gpu_conf = cpu_conf;
        gpu_conf.corr_strategy = strat;

        var gpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, gpu_conf);
        defer felix.deinitDicResults(allocator, &gpu_res);

        const stats = compareDicResults(&cpu_res, &gpu_res);
        printParityStats(@tagName(strat), stats);

        try std.testing.expectEqual(stats.total_entries, stats.cpu_valid);
        try std.testing.expectEqual(stats.total_entries, stats.gpu_valid);
        try std.testing.expect(stats.max_du < 1e-4);
        try std.testing.expect(stats.max_dv < 1e-4);
        try std.testing.expect(stats.max_dcost < 1e-5);
    }
}

test "hip_incremental_ref_update_parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const width: usize = 160;
    const height: usize = 144;
    var pair1 = try makeSyntheticPair(allocator, width, height, 3.25, -2.5);
    defer felix.deinitImage(allocator, &pair1[0]);
    defer felix.deinitImage(allocator, &pair1[1]);
    var pair2 = try makeSyntheticPair(allocator, width, height, 6.5, -5.0);
    defer felix.deinitImage(allocator, &pair2[0]);
    defer felix.deinitImage(allocator, &pair2[1]);
    var pair3 = try makeSyntheticPair(allocator, width, height, 9.75, -7.5);
    defer felix.deinitImage(allocator, &pair3[0]);
    defer felix.deinitImage(allocator, &pair3[1]);

    const imgs = [_]felix.Image{ pair1[0], pair1[1], pair2[1], pair3[1] };

    var roi = try felix.initRectRoiMask(allocator, width, height, 28, 28, 28, 28);
    defer felix.deinitRoiMask(allocator, &roi);

    const vals = [_]f64{ 1.0, 2.0 };
    for (vals) |inc_val| {
        const cpu_conf = felix.Config{
            .subset_size = 21,
            .subset_step = 12,
            .max_disp = 16,
            .corr_crit = .znssd,
            .shape_func = .affine,
            .optimizer = .icgn,
            .interp_routine = .bspline,
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .raster_repair,
            .incremental_cond = .image,
            .incremental_val = inc_val,
            .image_filter_kernel = 1,
            .precision_mode = .pure_f64,
            .num_threads = 2,
        };
        var gpu_conf = cpu_conf;
        gpu_conf.corr_strategy = .raster_repair_gpu;

        var cpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, cpu_conf);
        defer felix.deinitDicResults(allocator, &cpu_res);
        var gpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, gpu_conf);
        defer felix.deinitDicResults(allocator, &gpu_res);

        const stats = compareDicResults(&cpu_res, &gpu_res);
        var label_buf: [64]u8 = undefined;
        const label = std.fmt.bufPrint(
            &label_buf,
            "incremental image val={d:.0}",
            .{inc_val},
        ) catch "incremental";
        printParityStats(label, stats);

        try std.testing.expect(stats.gpu_valid == stats.cpu_valid);
        try std.testing.expect(stats.max_du < 1e-3);
        try std.testing.expect(stats.max_dv < 1e-3);
    }
}

test "hip_ssd_and_nssd_parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const width: usize = 160;
    const height: usize = 160;
    var imgs = try makeSyntheticAffinePair(
        allocator,
        width,
        height,
        2.2,
        -1.5,
        0.02,
        -0.01,
        0.01,
        -0.015,
        1.0,
        0.0,
    );
    defer felix.deinitImage(allocator, &imgs[0]);
    defer felix.deinitImage(allocator, &imgs[1]);

    var roi = try felix.initRectRoiMask(allocator, width, height, 28, 28, 28, 28);
    defer felix.deinitRoiMask(allocator, &roi);

    const crits = [_]felix.CorrCrit{ .ssd, .nssd };
    for (crits) |crit| {
        const cpu_conf = felix.Config{
            .subset_size = 21,
            .subset_step = 10,
            .max_disp = 16,
            .corr_crit = crit,
            .shape_func = .affine,
            .optimizer = .icgn,
            .interp_routine = .bspline,
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .raster,
            .image_filter_kernel = 1,
            .precision_mode = .pure_f64,
            .num_threads = 2,
        };
        var gpu_conf = cpu_conf;
        gpu_conf.corr_strategy = .raster_gpu;

        var cpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, cpu_conf);
        defer felix.deinitDicResults(allocator, &cpu_res);
        var gpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, gpu_conf);
        defer felix.deinitDicResults(allocator, &gpu_res);

        const stats = compareDicResults(&cpu_res, &gpu_res);
        var label_buf: [128]u8 = undefined;
        const label = std.fmt.bufPrint(
            &label_buf,
            "icgn affine {s}",
            .{@tagName(crit)},
        ) catch "icgn affine";
        printParityStats(label, stats);

        try std.testing.expectEqual(stats.total_entries, stats.cpu_valid);
        try std.testing.expectEqual(stats.total_entries, stats.gpu_valid);
        try std.testing.expect(stats.max_du < 1e-5);
        try std.testing.expect(stats.max_dv < 1e-5);
        try std.testing.expect(stats.max_dcost < 1e-6);
    }
}

test "hip_rigid_and_quad_shape_parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const width: usize = 160;
    const height: usize = 160;
    var imgs = try makeSyntheticAffinePair(
        allocator,
        width,
        height,
        2.1,
        -1.6,
        0.015,
        -0.01,
        0.008,
        -0.012,
        1.1,
        5.0,
    );
    defer felix.deinitImage(allocator, &imgs[0]);
    defer felix.deinitImage(allocator, &imgs[1]);

    var roi = try felix.initRectRoiMask(allocator, width, height, 28, 28, 28, 28);
    defer felix.deinitRoiMask(allocator, &roi);

    const shapes = [_]felix.ShapeFunc{ .rigid, .quad };
    for (shapes) |shape| {
        const cpu_conf = felix.Config{
            .subset_size = 21,
            .subset_step = 10,
            .max_disp = 16,
            .corr_crit = .znssd,
            .shape_func = shape,
            .optimizer = .icgn,
            .interp_routine = .bspline,
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .raster,
            .image_filter_kernel = 1,
            .precision_mode = .pure_f64,
            .num_threads = 2,
        };
        var gpu_conf = cpu_conf;
        gpu_conf.corr_strategy = .raster_gpu;

        var cpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, cpu_conf);
        defer felix.deinitDicResults(allocator, &cpu_res);
        var gpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, gpu_conf);
        defer felix.deinitDicResults(allocator, &gpu_res);

        const stats = compareDicResults(&cpu_res, &gpu_res);
        var label_buf: [128]u8 = undefined;
        const label = std.fmt.bufPrint(
            &label_buf,
            "icgn {s} znssd",
            .{@tagName(shape)},
        ) catch "icgn shape";
        printParityStats(label, stats);

        try std.testing.expectEqual(stats.total_entries, stats.cpu_valid);
        try std.testing.expectEqual(stats.total_entries, stats.gpu_valid);
        try std.testing.expect(stats.max_du < 1e-4);
        try std.testing.expect(stats.max_dv < 1e-4);
        try std.testing.expect(stats.max_dcost < 1e-5);
    }
}

test "hip_falm_optimizer_parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const width: usize = 160;
    const height: usize = 160;
    var imgs = try makeSyntheticAffinePair(
        allocator,
        width,
        height,
        2.0,
        -1.4,
        0.015,
        -0.008,
        0.008,
        -0.012,
        1.0,
        0.0,
    );
    defer felix.deinitImage(allocator, &imgs[0]);
    defer felix.deinitImage(allocator, &imgs[1]);

    var roi = try felix.initRectRoiMask(allocator, width, height, 28, 28, 28, 28);
    defer felix.deinitRoiMask(allocator, &roi);

    const cases = [_]struct { shape: felix.ShapeFunc, crit: felix.CorrCrit }{
        .{ .shape = .affine, .crit = .znssd },
        .{ .shape = .rigid, .crit = .ssd },
        .{ .shape = .quad, .crit = .nssd },
    };
    for (cases) |case| {
        const cpu_conf = felix.Config{
            .subset_size = 21,
            .subset_step = 10,
            .max_disp = 16,
            .corr_crit = case.crit,
            .shape_func = case.shape,
            .optimizer = .falm,
            .interp_routine = .bspline,
            .seed_strategy = .fft_multi_win,
            .corr_strategy = .raster,
            .image_filter_kernel = 1,
            .precision_mode = .pure_f64,
            .num_threads = 2,
        };
        var gpu_conf = cpu_conf;
        gpu_conf.corr_strategy = .raster_gpu;

        var cpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, cpu_conf);
        defer felix.deinitDicResults(allocator, &cpu_res);
        var gpu_res = try felix.correlate2dImages(allocator, io, &imgs, roi.mask, gpu_conf);
        defer felix.deinitDicResults(allocator, &gpu_res);

        const stats = compareDicResults(&cpu_res, &gpu_res);
        var label_buf: [128]u8 = undefined;
        const label = std.fmt.bufPrint(
            &label_buf,
            "falm {s} {s}",
            .{ @tagName(case.shape), @tagName(case.crit) },
        ) catch "falm";
        printParityStats(label, stats);

        try std.testing.expectEqual(stats.total_entries, stats.cpu_valid);
        try std.testing.expectEqual(stats.total_entries, stats.gpu_valid);
        try std.testing.expect(stats.max_du < 1e-4);
        try std.testing.expect(stats.max_dv < 1e-4);
        try std.testing.expect(stats.max_dcost < 1e-5);
    }
}
