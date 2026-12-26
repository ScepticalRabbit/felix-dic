// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
// Lifted 2D/3D strain test suite from pyvale/tests/strain/test_strain.py (commit 679ec2db)

const std = @import("std");
const lagomath = @import("lagomath");
const felix = @import("felix");

const Mat22 = lagomath.Mat(2, 2, f64);

fn makeAffineGrid(
    allocator: std.mem.Allocator,
    def_grad: [2][2]f64,
    nx: usize,
    ny: usize,
) !struct {
    ss_x: []i32,
    ss_y: []i32,
    u: []f64,
    v: []f64,
} {
    const total = nx * ny;
    const ss_x = try allocator.alloc(i32, total);
    errdefer allocator.free(ss_x);
    const ss_y = try allocator.alloc(i32, total);
    errdefer allocator.free(ss_y);
    const u = try allocator.alloc(f64, total);
    errdefer allocator.free(u);
    const v = try allocator.alloc(f64, total);
    errdefer allocator.free(v);

    for (0..ny) |jj| {
        for (0..nx) |ii| {
            const idx = jj * nx + ii;
            const px: i32 = @intCast(ii * 10);
            const py: i32 = @intCast(jj * 10);
            const xf: f64 = @floatFromInt(px);
            const yf: f64 = @floatFromInt(py);
            ss_x[idx] = px;
            ss_y[idx] = py;
            u[idx] = (def_grad[0][0] - 1.0) * xf + def_grad[0][1] * yf;
            v[idx] = def_grad[1][0] * xf + (def_grad[1][1] - 1.0) * yf;
        }
    }
    return .{ .ss_x = ss_x, .ss_y = ss_y, .u = u, .v = v };
}

fn referenceStrain2x2(def_grad: [2][2]f64, form: felix.StrainForm) [2][2]f64 {
    var f_mat = Mat22.initZeros();
    f_mat.mat = def_grad;
    const ft = f_mat.transpose();
    const c_mat = lagomath.matops.mulMatStack(2, 2, 2, f64, ft, f_mat);
    const b_mat = lagomath.matops.mulMatStack(2, 2, 2, f64, f_mat, ft);

    switch (form) {
        .green => return .{
            .{ 0.5 * (c_mat.mat[0][0] - 1.0), 0.5 * c_mat.mat[0][1] },
            .{ 0.5 * c_mat.mat[1][0], 0.5 * (c_mat.mat[1][1] - 1.0) },
        },
        .almansi => {
            const b_inv = lagomath.Mat22Ops.inv(f64, b_mat);
            return .{
                .{ 0.5 * (1.0 - b_inv.mat[0][0]), -0.5 * b_inv.mat[0][1] },
                .{ -0.5 * b_inv.mat[1][0], 0.5 * (1.0 - b_inv.mat[1][1]) },
            };
        },
        .hencky => {
            const eig = lagomath.linsolve.eigenSymStack(2, f64, c_mat) catch unreachable;
            var scaled = Mat22.initZeros();
            for (0..2) |cc| {
                const half_log = 0.5 * @log(eig.values.get(cc));
                for (0..2) |rr| {
                    scaled.mat[rr][cc] = eig.vectors.mat[rr][cc] * half_log;
                }
            }
            const h_mat = lagomath.matops.mulMatStack(
                2,
                2,
                2,
                f64,
                scaled,
                eig.vectors.transpose(),
            );
            return h_mat.mat;
        },
        .biot_lagrange => {
            const eig = lagomath.linsolve.eigenSymStack(2, f64, c_mat) catch unreachable;
            var scaled = Mat22.initZeros();
            for (0..2) |cc| {
                const root = @sqrt(eig.values.get(cc));
                for (0..2) |rr| {
                    scaled.mat[rr][cc] = eig.vectors.mat[rr][cc] * root;
                }
            }
            var u_mat = lagomath.matops.mulMatStack(
                2,
                2,
                2,
                f64,
                scaled,
                eig.vectors.transpose(),
            );
            u_mat.mat[0][0] -= 1.0;
            u_mat.mat[1][1] -= 1.0;
            return u_mat.mat;
        },
        .biot_euler => {
            const eig = lagomath.linsolve.eigenSymStack(2, f64, b_mat) catch unreachable;
            var scaled = Mat22.initZeros();
            for (0..2) |cc| {
                const root = @sqrt(eig.values.get(cc));
                for (0..2) |rr| {
                    scaled.mat[rr][cc] = eig.vectors.mat[rr][cc] * root;
                }
            }
            var v_mat = lagomath.matops.mulMatStack(
                2,
                2,
                2,
                f64,
                scaled,
                eig.vectors.transpose(),
            );
            v_mat.mat[0][0] -= 1.0;
            v_mat.mat[1][1] -= 1.0;
            return v_mat.mat;
        },
    }
}

fn runPartialWindowCase(
    allocator: std.mem.Allocator,
    io: std.Io,
    mask: []const bool,
    num_frames: usize,
    partial_window: f64,
    poly_order: felix.PolyOrder,
    stereo: bool,
    quadratic: bool,
    threads: usize,
    missing_centre: bool,
) !felix.StrainResults {
    const dim: usize = 11;
    const nwin = dim * dim;
    const total = num_frames * nwin;
    const nan_val = std.math.nan(f64);

    const ss_x = try allocator.alloc(i32, nwin);
    defer allocator.free(ss_x);
    const ss_y = try allocator.alloc(i32, nwin);
    defer allocator.free(ss_y);
    const u = try allocator.alloc(f64, total);
    defer allocator.free(u);
    const v = try allocator.alloc(f64, total);
    defer allocator.free(v);
    const w = try allocator.alloc(f64, total);
    defer allocator.free(w);
    const x_mm = try allocator.alloc(f64, total);
    defer allocator.free(x_mm);
    const y_mm = try allocator.alloc(f64, total);
    defer allocator.free(y_mm);
    const z_mm = try allocator.alloc(f64, total);
    defer allocator.free(z_mm);

    for (0..dim) |jj| {
        for (0..dim) |ii| {
            ss_x[jj * dim + ii] = @intCast(ii);
            ss_y[jj * dim + ii] = @intCast(jj);
        }
    }

    for (0..num_frames) |ff| {
        const foff = ff * nwin;
        for (0..dim) |jj| {
            const yf: f64 = @floatFromInt(jj);
            for (0..dim) |ii| {
                const xf: f64 = @floatFromInt(ii);
                const idx = foff + jj * dim + ii;
                const u_val = 0.02 * xf + (if (quadratic) 0.001 * xf * xf else 0.0);
                const v_val = 0.03 * yf;
                if (mask[idx]) {
                    u[idx] = u_val;
                    v[idx] = v_val;
                    w[idx] = 0.0;
                } else {
                    u[idx] = nan_val;
                    v[idx] = nan_val;
                    w[idx] = 0.0;
                }
                x_mm[idx] = if (missing_centre and ii == 5 and jj == 5) nan_val else xf;
                y_mm[idx] = yf;
                z_mm[idx] = 0.0;
            }
        }
    }

    return felix.calculateStrain(allocator, io, .{
        .nss_x = dim,
        .nss_y = dim,
        .num_frames = num_frames,
        .ss_x = ss_x,
        .ss_y = ss_y,
        .x_mm = if (stereo) x_mm else null,
        .y_mm = if (stereo) y_mm else null,
        .z_mm = if (stereo) z_mm else null,
        .u = u,
        .v = v,
        .w = w,
        .use_3d_coordinates = stereo,
    }, .{
        .window_size = 11,
        .poly_order = poly_order,
        .form = .green,
        .partial_window = partial_window,
        .num_threads = threads,
    });
}

test "test_partial_window_threshold_2d_and_3d" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var mask: [11 * 11]bool = @splat(true);
    for (0..11) |jj| {
        for (6..11) |ii| {
            mask[jj * 11 + ii] = false;
        }
    }

    const centre_idx: usize = 5 * 11 + 5;
    const orders = [_]felix.PolyOrder{ .q4, .q9 };
    const stereo_modes = [_]bool{ false, true };

    for (stereo_modes) |is_stereo| {
        for (orders) |order| {
            var res_ok = try runPartialWindowCase(
                allocator,
                io,
                &mask,
                1,
                0.5,
                order,
                is_stereo,
                false,
                1,
                false,
            );
            defer felix.deinitStrainResults(allocator, &res_ok);

            const exp_00: f64 = if (is_stereo) 1.0 / (1.0 - 0.02) else 1.02;
            const exp_11: f64 = if (is_stereo) 1.0 / (1.0 - 0.03) else 1.03;
            const fg = res_ok.def_grad[centre_idx * 6 ..];
            try std.testing.expectApproxEqAbs(exp_00, fg[0], 1e-12);
            try std.testing.expectApproxEqAbs(0.0, fg[1], 1e-12);
            try std.testing.expectApproxEqAbs(0.0, fg[2], 1e-12);
            try std.testing.expectApproxEqAbs(exp_11, fg[3], 1e-12);

            var res_fail = try runPartialWindowCase(
                allocator,
                io,
                &mask,
                1,
                0.55,
                order,
                is_stereo,
                false,
                1,
                false,
            );
            defer felix.deinitStrainResults(allocator, &res_fail);
            try std.testing.expectEqual(@as(u8, 0), res_fail.valid_window[centre_idx]);
            try std.testing.expect(std.math.isNan(res_fail.def_grad[centre_idx * 6 + 0]));
        }
    }
}

test "test_partial_window_original_centre_boundary_rank_and_threads" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // Original centre & boundary with quadratic field
    var mask_half: [11 * 11]bool = @splat(true);
    for (0..11) |jj| {
        for (6..11) |ii| {
            mask_half[jj * 11 + ii] = false;
        }
    }
    {
        var res = try runPartialWindowCase(
            allocator,
            io,
            &mask_half,
            1,
            0.0,
            .q9,
            false,
            true,
            1,
            false,
        );
        defer felix.deinitStrainResults(allocator, &res);
        try std.testing.expectApproxEqAbs(1.03, res.def_grad[(5 * 11 + 5) * 6 + 0], 1e-12);
        try std.testing.expectApproxEqAbs(1.02, res.def_grad[0], 1e-12);
    }

    // Full mask with partial_window=1.0: corner invalid, centre valid
    const mask_full: [11 * 11]bool = @splat(true);
    {
        var res = try runPartialWindowCase(
            allocator,
            io,
            &mask_full,
            1,
            1.0,
            .q9,
            false,
            false,
            1,
            false,
        );
        defer felix.deinitStrainResults(allocator, &res);
        try std.testing.expectEqual(@as(u8, 0), res.valid_window[0]);
        try std.testing.expectEqual(@as(u8, 1), res.valid_window[5 * 11 + 5]);
    }

    // Rank-deficient (single line) & empty frames
    var mask_3f: [3 * 11 * 11]bool = @splat(false);
    @memset(mask_3f[0 .. 11 * 11], true);
    for (0..11) |ii| {
        mask_3f[11 * 11 + 5 * 11 + ii] = true;
    }
    const orders = [_]felix.PolyOrder{ .q4, .q9 };
    for (orders) |order| {
        var res = try runPartialWindowCase(
            allocator,
            io,
            &mask_3f,
            3,
            0.0,
            order,
            false,
            false,
            1,
            false,
        );
        defer felix.deinitStrainResults(allocator, &res);
        try std.testing.expectEqual(@as(u8, 1), res.valid_window[5 * 11 + 5]);
        for (1..3) |ff| {
            for (0..(11 * 11)) |ii| {
                try std.testing.expectEqual(@as(u8, 0), res.valid_window[ff * 121 + ii]);
            }
        }
    }

    // 3D missing centre
    {
        var res = try runPartialWindowCase(
            allocator,
            io,
            &mask_full,
            1,
            0.0,
            .q9,
            true,
            false,
            1,
            true,
        );
        defer felix.deinitStrainResults(allocator, &res);
        try std.testing.expectEqual(@as(u8, 0), res.valid_window[5 * 11 + 5]);
    }

    // Thread equivalence (1 vs 4 threads)
    var mask_hole: [11 * 11]bool = @splat(true);
    for (2..4) |jj| {
        for (3..5) |ii| {
            mask_hole[jj * 11 + ii] = false;
        }
    }
    var r1 = try runPartialWindowCase(
        allocator,
        io,
        &mask_hole,
        1,
        0.25,
        .q9,
        false,
        false,
        1,
        false,
    );
    defer felix.deinitStrainResults(allocator, &r1);
    var r4 = try runPartialWindowCase(
        allocator,
        io,
        &mask_hole,
        1,
        0.25,
        .q9,
        false,
        false,
        4,
        false,
    );
    defer felix.deinitStrainResults(allocator, &r4);
    for (0..r1.def_grad.len) |ii| {
        if (std.math.isNan(r1.def_grad[ii])) {
            try std.testing.expect(std.math.isNan(r4.def_grad[ii]));
        } else {
            try std.testing.expectApproxEqAbs(r1.def_grad[ii], r4.def_grad[ii], 1e-14);
        }
    }
}

test "test_invalid_partial_window_values" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const ss_x = [_]i32{0};
    const ss_y = [_]i32{0};
    const u = [_]f64{0.0};
    const v = [_]f64{0.0};
    const bad = [_]f64{ -0.1, 1.1, std.math.nan(f64), std.math.inf(f64) };

    for (bad) |val| {
        try std.testing.expectError(
            error.InvalidPartialWindow,
            felix.calculateStrain(allocator, io, .{
                .nss_x = 1,
                .nss_y = 1,
                .num_frames = 1,
                .ss_x = &ss_x,
                .ss_y = &ss_y,
                .u = &u,
                .v = &v,
            }, .{ .partial_window = val }),
        );
    }
}

test "test_all_30_strain_formulations_and_deformations_plus_principals" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const pi12 = std.math.pi / 12.0;
    const cos_a = @cos(pi12);
    const sin_a = @sin(pi12);

    const deformations = [_][2][2]f64{
        .{ .{ 1.02, 0.0 }, .{ 0.0, 1.0 } },
        .{ .{ 1.0, 0.0 }, .{ 0.0, 1.03 } },
        .{ .{ 1.0, 0.05 }, .{ 0.0, 1.0 } },
        .{ .{ 1.0, 0.0 }, .{ 0.05, 1.0 } },
        .{ .{ 1.02, 0.03 }, .{ 0.0, 1.01 } },
        .{ .{ cos_a, -sin_a }, .{ sin_a, cos_a } },
    };
    const forms = [_]felix.StrainForm{
        .green,
        .almansi,
        .biot_lagrange,
        .biot_euler,
        .hencky,
    };

    for (deformations) |def_grad| {
        const grid = try makeAffineGrid(allocator, def_grad, 30, 30);
        defer allocator.free(grid.ss_x);
        defer allocator.free(grid.ss_y);
        defer allocator.free(grid.u);
        defer allocator.free(grid.v);

        for (forms) |form| {
            var res = try felix.calculateStrain(allocator, io, .{
                .nss_x = 30,
                .nss_y = 30,
                .num_frames = 1,
                .ss_x = grid.ss_x,
                .ss_y = grid.ss_y,
                .u = grid.u,
                .v = grid.v,
            }, .{
                .window_size = 5,
                .poly_order = .q9,
                .form = form,
                .partial_window = 1.0,
                .num_threads = 1,
            });
            defer felix.deinitStrainResults(allocator, &res);

            const expected = referenceStrain2x2(def_grad, form);
            var exp_m = Mat22.initZeros();
            exp_m.mat = expected;
            const exp_p = try lagomath.linsolve.eigenValuesSymStack(2, f64, exp_m);

            var valid_count: usize = 0;
            for (0..res.nwindows) |ii| {
                if (res.valid_window[ii] == 0) {
                    continue;
                }
                valid_count += 1;
                const fg = res.def_grad[ii * 6 ..];
                const st = res.strain[ii * 4 ..];
                try std.testing.expectApproxEqAbs(def_grad[0][0], fg[0], 1e-7);
                try std.testing.expectApproxEqAbs(def_grad[0][1], fg[1], 1e-7);
                try std.testing.expectApproxEqAbs(def_grad[1][0], fg[2], 1e-7);
                try std.testing.expectApproxEqAbs(def_grad[1][1], fg[3], 1e-7);

                try std.testing.expectApproxEqAbs(expected[0][0], st[0], 1e-7);
                try std.testing.expectApproxEqAbs(expected[0][1], st[1], 1e-7);
                try std.testing.expectApproxEqAbs(expected[1][0], st[2], 1e-7);
                try std.testing.expectApproxEqAbs(expected[1][1], st[3], 1e-7);

                try std.testing.expectApproxEqAbs(
                    exp_p.get(1),
                    res.principal_strain[ii * 2 + 0],
                    1e-7,
                );
                try std.testing.expectApproxEqAbs(
                    exp_p.get(0),
                    res.principal_strain[ii * 2 + 1],
                    1e-7,
                );
                try std.testing.expect(
                    res.principal_strain[ii * 2 + 0] >= res.principal_strain[ii * 2 + 1],
                );
            }
            try std.testing.expectEqual(@as(usize, 26 * 26), valid_count);
        }
    }
}
