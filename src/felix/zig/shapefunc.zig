// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const config = @import("config.zig");

pub const MAX_PARAMS: usize = 12;

pub fn WarpPoint(comptime T: type) type {
    return struct {
        x: T,
        y: T,
    };
}

pub fn warpPixel(
    comptime T: type,
    comptime SHAPE: config.ShapeFunc,
    local_x: T,
    local_y: T,
    params: []const T,
) WarpPoint(T) {
    return switch (SHAPE) {
        .rigid => .{
            .x = params[0] + local_x,
            .y = params[1] + local_y,
        },
        .affine => .{
            .x = params[0] + (1.0 + params[2]) * local_x + params[3] * local_y,
            .y = params[1] + (1.0 + params[5]) * local_y + params[4] * local_x,
        },
        .quad => .{
            .x = params[0] + (1.0 + params[2]) * local_x + params[3] * local_y +
                params[6] * local_x * local_x + params[7] * local_x * local_y +
                params[8] * local_y * local_y,
            .y = params[1] + (1.0 + params[5]) * local_y + params[4] * local_x +
                params[9] * local_x * local_x + params[10] * local_x * local_y +
                params[11] * local_y * local_y,
        },
    };
}

pub fn warpPixelRuntime(
    comptime T: type,
    shape: config.ShapeFunc,
    local_x: T,
    local_y: T,
    params: []const T,
) WarpPoint(T) {
    return switch (shape) {
        .rigid => warpPixel(T, .rigid, local_x, local_y, params),
        .affine => warpPixel(T, .affine, local_x, local_y, params),
        .quad => warpPixel(T, .quad, local_x, local_y, params),
    };
}

pub fn getDisplacement(
    comptime T: type,
    comptime SHAPE: config.ShapeFunc,
    local_x: T,
    local_y: T,
    params: []const T,
) WarpPoint(T) {
    if (SHAPE == .rigid) {
        return .{ .x = params[0], .y = params[1] };
    }
    const warped = warpPixel(T, SHAPE, local_x, local_y, params);
    return .{
        .x = warped.x - local_x,
        .y = warped.y - local_y,
    };
}

pub fn getDshapeDp(
    comptime T: type,
    comptime SHAPE: config.ShapeFunc,
    local_x: T,
    local_y: T,
    dfdx: T,
    dfdy: T,
    dfdp_out: []T,
) void {
    switch (SHAPE) {
        .rigid => {
            dfdp_out[0] = dfdx;
            dfdp_out[1] = dfdy;
        },
        .affine => {
            dfdp_out[0] = dfdx;
            dfdp_out[1] = dfdy;
            dfdp_out[2] = dfdx * local_x;
            dfdp_out[3] = dfdx * local_y;
            dfdp_out[4] = dfdy * local_x;
            dfdp_out[5] = dfdy * local_y;
        },
        .quad => {
            const xx = local_x * local_x;
            const xy = local_x * local_y;
            const yy = local_y * local_y;
            dfdp_out[0] = dfdx;
            dfdp_out[1] = dfdy;
            dfdp_out[2] = dfdx * local_x;
            dfdp_out[3] = dfdx * local_y;
            dfdp_out[4] = dfdy * local_x;
            dfdp_out[5] = dfdy * local_y;
            dfdp_out[6] = dfdx * xx;
            dfdp_out[7] = dfdx * xy;
            dfdp_out[8] = dfdx * yy;
            dfdp_out[9] = dfdy * xx;
            dfdp_out[10] = dfdy * xy;
            dfdp_out[11] = dfdy * yy;
        },
    }
}

pub fn composeInverse(
    comptime T: type,
    comptime SHAPE: config.ShapeFunc,
    params: []const T,
    delta_p: []const T,
    params_new_out: []T,
) void {
    switch (SHAPE) {
        .rigid => {
            params_new_out[0] = params[0] - delta_p[0];
            params_new_out[1] = params[1] - delta_p[1];
        },
        .affine => composeInverseAffine(T, params, delta_p, params_new_out),
        .quad => composeInverseQuad(T, params, delta_p, params_new_out),
    }
}

fn composeInverseAffine(
    comptime T: type,
    params: []const T,
    delta_p: []const T,
    params_new_out: []T,
) void {
    const a00 = 1.0 + params[2];
    const a01 = params[3];
    const a10 = params[4];
    const a11 = 1.0 + params[5];

    const b00 = 1.0 + delta_p[2];
    const b01 = delta_p[3];
    const b10 = delta_p[4];
    const b11 = 1.0 + delta_p[5];

    const det_b = b00 * b11 - b01 * b10;
    const inv_b00 = b11 / det_b;
    const inv_b01 = -b01 / det_b;
    const inv_b10 = -b10 / det_b;
    const inv_b11 = b00 / det_b;

    const c00 = a00 * inv_b00 + a01 * inv_b10;
    const c01 = a00 * inv_b01 + a01 * inv_b11;
    const c10 = a10 * inv_b00 + a11 * inv_b10;
    const c11 = a10 * inv_b01 + a11 * inv_b11;

    params_new_out[0] = params[0] - (c00 * delta_p[0] + c01 * delta_p[1]);
    params_new_out[1] = params[1] - (c10 * delta_p[0] + c11 * delta_p[1]);
    params_new_out[2] = c00 - 1.0;
    params_new_out[3] = c01;
    params_new_out[4] = c10;
    params_new_out[5] = c11 - 1.0;
}

fn invert2x2(comptime T: type, mat: [2][2]T, inv_out: *[2][2]T) bool {
    const det = mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0];
    const det_eps: T = if (T == f32) 1e-10 else 1e-14;
    if (@abs(det) < det_eps) {
        return false;
    }
    inv_out[0][0] = mat[1][1] / det;
    inv_out[0][1] = -mat[0][1] / det;
    inv_out[1][0] = -mat[1][0] / det;
    inv_out[1][1] = mat[0][0] / det;
    return true;
}

fn evalQuad(comptime T: type, params: []const T, coord_x: T, coord_y: T) WarpPoint(T) {
    return .{
        .x = params[0] + (1.0 + params[2]) * coord_x + params[3] * coord_y +
            params[6] * coord_x * coord_x + params[7] * coord_x * coord_y +
            params[8] * coord_y * coord_y,
        .y = params[1] + params[4] * coord_x + (1.0 + params[5]) * coord_y +
            params[9] * coord_x * coord_x + params[10] * coord_x * coord_y +
            params[11] * coord_y * coord_y,
    };
}

fn quadJac(comptime T: type, params: []const T, coord_x: T, coord_y: T) [2][2]T {
    return .{
        .{
            1.0 + params[2] + 2.0 * params[6] * coord_x + params[7] * coord_y,
            params[3] + params[7] * coord_x + 2.0 * params[8] * coord_y,
        },
        .{
            params[4] + 2.0 * params[9] * coord_x + params[10] * coord_y,
            1.0 + params[5] + params[10] * coord_x + 2.0 * params[11] * coord_y,
        },
    };
}

fn transformQuad(
    comptime T: type,
    qxx: T,
    qxy: T,
    qyy: T,
    mat: [2][2]T,
) [3]T {
    const ax = mat[0][0];
    const ay = mat[0][1];
    const bx = mat[1][0];
    const by = mat[1][1];
    return .{
        qxx * ax * ax + qxy * ax * bx + qyy * bx * bx,
        2.0 * qxx * ax * ay + qxy * (ax * by + ay * bx) + 2.0 * qyy * bx * by,
        qxx * ay * ay + qxy * ay * by + qyy * by * by,
    };
}

fn composeInverseQuad(
    comptime T: type,
    params: []const T,
    delta_p: []const T,
    params_new_out: []T,
) void {
    var center = [2]T{ 0.0, 0.0 };
    const affine_dp = [2][2]T{
        .{ 1.0 + delta_p[2], delta_p[3] },
        .{ delta_p[4], 1.0 + delta_p[5] },
    };
    var inv_affine_dp: [2][2]T = undefined;
    if (invert2x2(T, affine_dp, &inv_affine_dp)) {
        center[0] = -(inv_affine_dp[0][0] * delta_p[0] + inv_affine_dp[0][1] * delta_p[1]);
        center[1] = -(inv_affine_dp[1][0] * delta_p[0] + inv_affine_dp[1][1] * delta_p[1]);
    }

    const newton_eps: T = if (T == f32) 1e-6 else 1e-14;
    for (0..8) |_| {
        const val = evalQuad(T, delta_p, center[0], center[1]);
        if (@max(@abs(val.x), @abs(val.y)) < newton_eps) {
            break;
        }
        const jac = quadJac(T, delta_p, center[0], center[1]);
        var inv_jac: [2][2]T = undefined;
        if (!invert2x2(T, jac, &inv_jac)) {
            break;
        }
        center[0] -= inv_jac[0][0] * val.x + inv_jac[0][1] * val.y;
        center[1] -= inv_jac[1][0] * val.x + inv_jac[1][1] * val.y;
    }

    const dp_jac = quadJac(T, delta_p, center[0], center[1]);
    var inv_dp_jac: [2][2]T = undefined;
    if (!invert2x2(T, dp_jac, &inv_dp_jac)) {
        @memset(params_new_out[0..12], 0.0);
        return;
    }

    const dp_quad0 = transformQuad(T, delta_p[6], delta_p[7], delta_p[8], inv_dp_jac);
    const dp_quad1 = transformQuad(T, delta_p[9], delta_p[10], delta_p[11], inv_dp_jac);

    var inv_quad: [2][3]T = undefined;
    for (0..3) |kk| {
        inv_quad[0][kk] = -(inv_dp_jac[0][0] * dp_quad0[kk] +
            inv_dp_jac[0][1] * dp_quad1[kk]);
        inv_quad[1][kk] = -(inv_dp_jac[1][0] * dp_quad0[kk] +
            inv_dp_jac[1][1] * dp_quad1[kk]);
    }

    const p_at_c = evalQuad(T, params, center[0], center[1]);
    const p_jac = quadJac(T, params, center[0], center[1]);

    var linear: [2][2]T = undefined;
    var quad_terms: [2][3]T = undefined;
    for (0..2) |rr| {
        for (0..2) |cc| {
            linear[rr][cc] = p_jac[rr][0] * inv_dp_jac[0][cc] +
                p_jac[rr][1] * inv_dp_jac[1][cc];
        }
        for (0..3) |kk| {
            quad_terms[rr][kk] = p_jac[rr][0] * inv_quad[0][kk] +
                p_jac[rr][1] * inv_quad[1][kk];
        }
    }

    const p_quad0 = transformQuad(T, params[6], params[7], params[8], inv_dp_jac);
    const p_quad1 = transformQuad(T, params[9], params[10], params[11], inv_dp_jac);
    for (0..3) |kk| {
        quad_terms[0][kk] += p_quad0[kk];
        quad_terms[1][kk] += p_quad1[kk];
    }

    params_new_out[0] = p_at_c.x;
    params_new_out[1] = p_at_c.y;
    params_new_out[2] = linear[0][0] - 1.0;
    params_new_out[3] = linear[0][1];
    params_new_out[4] = linear[1][0];
    params_new_out[5] = linear[1][1] - 1.0;
    params_new_out[6] = quad_terms[0][0];
    params_new_out[7] = quad_terms[0][1];
    params_new_out[8] = quad_terms[0][2];
    params_new_out[9] = quad_terms[1][0];
    params_new_out[10] = quad_terms[1][1];
    params_new_out[11] = quad_terms[1][2];
}
