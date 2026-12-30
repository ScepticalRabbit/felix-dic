// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const lagomath = @import("lagomath");
const calib_mod = @import("calib.zig");
const fourier_mod = @import("fourier.zig");
const interp_mod = @import("interp.zig");
const parachunkexec = @import("parachunkexec.zig");
const results_mod = @import("results.zig");
const subset_mod = @import("subset.zig");

const Mat33 = lagomath.Mat(3, 3, f64);
const Mat44 = lagomath.Mat(4, 4, f64);
const Vec3 = lagomath.Vec(3, f64);

pub const StereoGeometry = struct {
    k0: Mat33,
    k1: Mat33,
    rot: Mat33,
    t_skew: Mat33,
    fundamental: Mat33,
};

pub fn cameraMatrix(cam: calib_mod.CamIntrinsics) Mat33 {
    var k_mat = Mat33.initZeros();
    k_mat.mat[0][0] = cam.fx;
    k_mat.mat[0][1] = cam.fs;
    k_mat.mat[0][2] = cam.cx;
    k_mat.mat[1][1] = cam.fy;
    k_mat.mat[1][2] = cam.cy;
    k_mat.mat[2][2] = 1.0;
    return k_mat;
}

pub fn skewTranslation(t: [3]f64) Mat33 {
    var tx = Mat33.initZeros();
    tx.mat[0][1] = -t[2];
    tx.mat[0][2] = t[1];
    tx.mat[1][0] = t[2];
    tx.mat[1][2] = -t[0];
    tx.mat[2][0] = -t[1];
    tx.mat[2][1] = t[0];
    return tx;
}

pub fn rotationFromEuler(rot_deg: [3]f64) Mat33 {
    const deg_to_rad = std.math.pi / 180.0;
    const theta = rot_deg[0] * deg_to_rad;
    const phi = rot_deg[1] * deg_to_rad;
    const psi = rot_deg[2] * deg_to_rad;

    var rx = Mat33.initZeros();
    rx.mat[0][0] = 1.0;
    rx.mat[1][1] = @cos(theta);
    rx.mat[1][2] = -@sin(theta);
    rx.mat[2][1] = @sin(theta);
    rx.mat[2][2] = @cos(theta);

    var ry = Mat33.initZeros();
    ry.mat[0][0] = @cos(phi);
    ry.mat[0][2] = @sin(phi);
    ry.mat[1][1] = 1.0;
    ry.mat[2][0] = -@sin(phi);
    ry.mat[2][2] = @cos(phi);

    var rz = Mat33.initZeros();
    rz.mat[0][0] = @cos(psi);
    rz.mat[0][1] = -@sin(psi);
    rz.mat[1][0] = @sin(psi);
    rz.mat[1][1] = @cos(psi);
    rz.mat[2][2] = 1.0;

    const ry_rx = lagomath.matops.mulMatStack(3, 3, 3, f64, ry, rx);
    return lagomath.matops.mulMatStack(3, 3, 3, f64, rz, ry_rx);
}

pub fn fundamentalMatrix(k0: Mat33, k1: Mat33, t_skew: Mat33, rot: Mat33) Mat33 {
    const k0_inv = lagomath.Mat33Ops.inv(f64, k0);
    const k1_inv_t = lagomath.Mat33Ops.inv(f64, k1).transpose();
    const tx_r = lagomath.matops.mulMatStack(3, 3, 3, f64, t_skew, rot);
    const tmp = lagomath.matops.mulMatStack(3, 3, 3, f64, k1_inv_t, tx_r);
    var f_mat = lagomath.matops.mulMatStack(3, 3, 3, f64, tmp, k0_inv);

    var sum_sq: f64 = 0.0;
    for (0..3) |rr| {
        for (0..3) |cc| {
            sum_sq += f_mat.mat[rr][cc] * f_mat.mat[rr][cc];
        }
    }
    const inv_norm = 1.0 / @sqrt(sum_sq);
    for (0..3) |rr| {
        for (0..3) |cc| {
            f_mat.mat[rr][cc] *= inv_norm;
        }
    }
    return f_mat;
}

pub fn computeStereoGeometry(calib: calib_mod.Calib) StereoGeometry {
    const k0 = cameraMatrix(calib.cam0);
    const k1 = cameraMatrix(calib.cam1);
    const t_skew = skewTranslation(calib.translation);
    const rot = rotationFromEuler(calib.rotation);
    const fund = fundamentalMatrix(k0, k1, t_skew, rot);
    return .{
        .k0 = k0,
        .k1 = k1,
        .rot = rot,
        .t_skew = t_skew,
        .fundamental = fund,
    };
}

pub fn undistortPoint(
    x_dist: f64,
    y_dist: f64,
    k_mat: Mat33,
    dist: [5]f64,
) [2]f64 {
    const fx = k_mat.mat[0][0];
    const fy = k_mat.mat[1][1];
    const fs = k_mat.mat[0][1];
    const cx = k_mat.mat[0][2];
    const cy = k_mat.mat[1][2];

    const k1 = dist[0];
    const k2 = dist[1];
    const p1 = dist[2];
    const p2 = dist[3];
    const k3 = dist[4];

    const y_n = (y_dist - cy) / fy;
    const x_n = (x_dist - cx - fs * y_n) / fx;

    var x_u = x_n;
    var y_u = y_n;

    for (0..100) |_| {
        const r2 = x_u * x_u + y_u * y_u;
        const r4 = r2 * r2;
        const r6 = r2 * r4;
        const radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;

        const dx = 2.0 * p1 * x_u * y_u + p2 * (r2 + 2.0 * x_u * x_u);
        const dy = p1 * (r2 + 2.0 * y_u * y_u) + 2.0 * p2 * x_u * y_u;

        const ex = x_n - (x_u * radial + dx);
        const ey = y_n - (y_u * radial + dy);
        if (@abs(ex) < 1e-12 and @abs(ey) < 1e-12) {
            break;
        }

        const drad_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4;
        const drad_dxu = 2.0 * x_u * drad_dr2;
        const drad_dyu = 2.0 * y_u * drad_dr2;

        const j00 = radial + x_u * drad_dxu + 2.0 * p1 * y_u + 6.0 * p2 * x_u;
        const j01 = x_u * drad_dyu + 2.0 * p1 * x_u + 2.0 * p2 * y_u;
        const j10 = y_u * drad_dxu + 2.0 * p1 * x_u + 2.0 * p2 * y_u;
        const j11 = radial + y_u * drad_dyu + 6.0 * p1 * y_u + 2.0 * p2 * x_u;

        const det = j00 * j11 - j01 * j10;
        if (@abs(det) < 1e-14) {
            break;
        }
        x_u += (j11 * ex - j01 * ey) / det;
        y_u += (j00 * ey - j10 * ex) / det;
    }

    return .{ x_u, y_u };
}

pub const EpiLine = struct {
    nearest: [2]f64,
    dir: [2]f64,
};

pub fn computeEpi(px_x: f64, px_y: f64, fund: Mat33) EpiLine {
    const pt = lagomath.initVec3(f64, px_x, px_y, 1.0);
    const line = lagomath.matops.mulVecStack(3, 3, f64, fund, pt);
    const aa = line.get(0);
    const bb = line.get(1);
    const cc = line.get(2);
    const denom = aa * aa + bb * bb;
    const nrm = @sqrt(denom);
    const t_param = (aa * px_x + bb * px_y + cc) / denom;

    var dir_x = -bb / nrm;
    var dir_y = aa / nrm;
    if (dir_x < 0.0) {
        dir_x = -dir_x;
        dir_y = -dir_y;
    }
    return .{
        .nearest = .{ px_x - aa * t_param, px_y - bb * t_param },
        .dir = .{ dir_x, dir_y },
    };
}

pub fn getRigidTranslationFromRectifiedFft(
    allocator: std.mem.Allocator,
    cx: f64,
    cy: f64,
    ss_size_x: usize,
    ss_size_y: usize,
    window_size_x: usize,
    window_size_y: usize,
    fund: Mat33,
    interp_ref: *const interp_mod.Interpolator(f64),
    interp_def: *const interp_mod.Interpolator(f64),
    offset_x: f64,
    offset_y: f64,
    params_out: []f64,
) !void {
    var fft = try fourier_mod.FftWorkspace(f64).init(allocator, window_size_x, window_size_y);
    defer fft.deinit(allocator);

    fft.fillRefSubsetAtCentre(f64, cx, cy, ss_size_x, ss_size_y, interp_ref);

    const epi = computeEpi(cx + offset_x, cy + offset_y, fund);
    const dir_x = epi.dir[0];
    const dir_y = epi.dir[1];
    const perp_x = dir_y;
    const perp_y = -dir_x;

    const win_half_x: f64 = @floatFromInt(window_size_x / 2);
    const win_half_y: f64 = @floatFromInt(window_size_y / 2);

    for (0..window_size_y) |yy| {
        const dy = @as(f64, @floatFromInt(yy)) - win_half_y;
        const row_off = yy * window_size_x;
        for (0..window_size_x) |xx| {
            const dx = @as(f64, @floatFromInt(xx)) - win_half_x;
            const sample_x = epi.nearest[0] + dx * dir_x - dy * perp_x;
            const sample_y = epi.nearest[1] + dx * dir_y - dy * perp_y;
            fft.ss_def.vals[row_off + xx] = interp_def.eval(sample_x, sample_y);
        }
    }

    const normed_ref = fft.zeroNormRefCentered(ss_size_x, ss_size_y);
    const normed_def = fft.zeroNormDefFull();

    var peak_x: f64 = 0.0;
    var peak_y: f64 = 0.0;
    if (normed_ref and normed_def) {
        fft.correlate();
        const peak = fft.getPeak(true);
        peak_x = peak.peak_x;
        peak_y = peak.peak_y;
    }

    const unrect_x = epi.nearest[0] + peak_x * dir_x - peak_y * perp_x;
    const unrect_y = epi.nearest[1] + peak_x * dir_y - peak_y * perp_y;

    @memset(params_out, 0.0);
    params_out[0] = unrect_x - cx;
    params_out[1] = unrect_y - cy;
    if (params_out.len >= 6) {
        params_out[2] = dir_x - 1.0;
        params_out[3] = -perp_x;
        params_out[4] = dir_y;
        params_out[5] = -perp_y - 1.0;
    }
}

pub fn pixelToWorld(
    exec: *parachunkexec.ParaChunkExecutor,
    ss_grid: *const subset_mod.SubsetGrid,
    calib: calib_mod.Calib,
    geom: StereoGeometry,
    temporal: *const results_mod.ResultArrays,
    stereo_ref: *results_mod.ResultArrays,
    stereo_def: *results_mod.ResultArrays,
    first_frame: bool,
) !void {
    const Ctx = struct {
        ss_grid: *const subset_mod.SubsetGrid,
        calib: calib_mod.Calib,
        geom: StereoGeometry,
        temporal: *const results_mod.ResultArrays,
        stereo_ref: *const results_mod.ResultArrays,
        stereo_def: *results_mod.ResultArrays,
        first_frame: bool,

        fn run(ctx_ptr: *anyopaque, _: usize, start_ss: usize, end_ss: usize) void {
            const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const rot = ctx.geom.rot;
            const tr = ctx.calib.translation;
            const k0 = ctx.geom.k0;
            const k1 = ctx.geom.k1;
            const fund = ctx.geom.fundamental;
            const nan_val = std.math.nan(f64);

            // P0 = [I | 0], P1 = [R | t]
            const p0 = [3][4]f64{
                .{ 1.0, 0.0, 0.0, 0.0 },
                .{ 0.0, 1.0, 0.0, 0.0 },
                .{ 0.0, 0.0, 1.0, 0.0 },
            };
            const p1 = [3][4]f64{
                .{ rot.mat[0][0], rot.mat[0][1], rot.mat[0][2], tr[0] },
                .{ rot.mat[1][0], rot.mat[1][1], rot.mat[1][2], tr[1] },
                .{ rot.mat[2][0], rot.mat[2][1], rot.mat[2][2], tr[2] },
            };

            for (start_ss..end_ss) |ss| {
                if ((!ctx.first_frame and !ctx.temporal.valid_match[ss]) or
                    !ctx.stereo_def.valid_match[ss])
                {
                    continue;
                }

                const cx_l = ctx.ss_grid.coords[2 * ss] + ctx.temporal.u[ss];
                const cy_l = ctx.ss_grid.coords[2 * ss + 1] + ctx.temporal.v[ss];
                const cx_r = ctx.ss_grid.coords[2 * ss] + ctx.stereo_def.u[ss];
                const cy_r = ctx.ss_grid.coords[2 * ss + 1] + ctx.stereo_def.v[ss];

                const ul = undistortPoint(cx_l, cy_l, k0, ctx.calib.cam0.distortion);
                const ur = undistortPoint(cx_r, cy_r, k1, ctx.calib.cam1.distortion);

                const xl = lagomath.initVec3(f64, ul[0], ul[1], 1.0);
                const xr = lagomath.initVec3(f64, ur[0], ur[1], 1.0);

                // Epipolar distance in undistorted pixel space
                const left_px = lagomath.matops.mulVecStack(3, 3, f64, k0, xl);
                const right_px = lagomath.matops.mulVecStack(3, 3, f64, k1, xr);
                const left_h = left_px.mulScal(1.0 / left_px.get(2));
                const right_h = right_px.mulScal(1.0 / right_px.get(2));
                const line = lagomath.matops.mulVecStack(3, 3, f64, fund, left_h);
                const line_norm = std.math.hypot(line.get(0), line.get(1));
                ctx.stereo_def.epi_dist_px.?[ss] = if (line_norm > 0.0)
                    @abs(line.dot(right_h)) / line_norm
                else
                    nan_val;

                // 4x4 DLT triangulation matrix
                var a_mat = Mat44.initZeros();
                for (0..4) |cc| {
                    a_mat.mat[0][cc] = ul[0] * p0[2][cc] - p0[0][cc];
                    a_mat.mat[1][cc] = ul[1] * p0[2][cc] - p0[1][cc];
                    a_mat.mat[2][cc] = ur[0] * p1[2][cc] - p1[0][cc];
                    a_mat.mat[3][cc] = ur[1] * p1[2][cc] - p1[1][cc];
                }

                const x_hom = lagomath.linsolve.smallestRightSingularVecStack(
                    4,
                    4,
                    f64,
                    a_mat,
                ) catch {
                    ctx.stereo_def.valid_match[ss] = false;
                    continue;
                };
                const inv_w = 1.0 / x_hom.get(3);
                const x_mm = x_hom.get(0) * inv_w;
                const y_mm = x_hom.get(1) * inv_w;
                const z_mm = x_hom.get(2) * inv_w;

                ctx.stereo_def.x_world.?[ss] = x_mm;
                ctx.stereo_def.y_world.?[ss] = y_mm;
                ctx.stereo_def.z_world.?[ss] = z_mm;

                if (ctx.first_frame) {
                    ctx.stereo_def.u_world.?[ss] = 0.0;
                    ctx.stereo_def.v_world.?[ss] = 0.0;
                    ctx.stereo_def.w_world.?[ss] = 0.0;
                } else {
                    const rx = ctx.stereo_ref.x_world.?[ss];
                    const ry = ctx.stereo_ref.y_world.?[ss];
                    const rz = ctx.stereo_ref.z_world.?[ss];
                    const ru = ctx.stereo_ref.u_world.?[ss];
                    const rv = ctx.stereo_ref.v_world.?[ss];
                    const rw = ctx.stereo_ref.w_world.?[ss];
                    if (!ctx.stereo_ref.valid_match[ss] or
                        !std.math.isFinite(rx) or
                        !std.math.isFinite(ry) or
                        !std.math.isFinite(rz) or
                        !std.math.isFinite(ru) or
                        !std.math.isFinite(rv) or
                        !std.math.isFinite(rw))
                    {
                        ctx.stereo_def.u_world.?[ss] = nan_val;
                        ctx.stereo_def.v_world.?[ss] = nan_val;
                        ctx.stereo_def.w_world.?[ss] = nan_val;
                        ctx.stereo_def.valid_match[ss] = false;
                    } else {
                        ctx.stereo_def.u_world.?[ss] = (x_mm - rx) + ru;
                        ctx.stereo_def.v_world.?[ss] = (y_mm - ry) + rv;
                        ctx.stereo_def.w_world.?[ss] = (z_mm - rz) + rw;
                    }
                }
            }
        }
    };

    var ctx = Ctx{
        .ss_grid = ss_grid,
        .calib = calib,
        .geom = geom,
        .temporal = temporal,
        .stereo_ref = stereo_ref,
        .stereo_def = stereo_def,
        .first_frame = first_frame,
    };
    try exec.runStaticRange(&ctx, Ctx.run, ss_grid.num);
    if (first_frame and stereo_ref != stereo_def) {
        stereo_ref.copyFrom(stereo_def.*);
    }
}
