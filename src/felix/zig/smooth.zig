// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const lagomath = @import("lagomath");

pub const PolyOrder = enum {
    q4,
    q9,

    pub fn numTerms(self: PolyOrder) usize {
        return switch (self) {
            .q4 => 4,
            .q9 => 9,
        };
    }
};

/// Fits Q4 (N=4) or Q9 (N=9) polynomials simultaneously to (u, v, w) using
/// Lagomath column-pivoted Householder QR on caller-provided scratch buffers.
/// Coordinates (x, y) must be relative to the window evaluation centre.
/// Returns true when the design matrix has full column rank N and all output
/// coefficients are finite.
pub fn fitDisplacements(
    comptime N: usize,
    coord_x: []const f64,
    coord_y: []const f64,
    disp_u: []const f64,
    disp_v: []const f64,
    disp_w: []const f64,
    a_work: []f64,
    b_work: []f64,
    coeffs_out: *lagomath.Mat(N, 3, f64),
) bool {
    const num_pts = coord_x.len;
    if (num_pts < N) {
        return false;
    }

    const a_slice = a_work[0 .. num_pts * N];
    const b_slice = b_work[0 .. num_pts * 3];

    for (0..num_pts) |ii| {
        const xx = coord_x[ii];
        const yy = coord_y[ii];
        const row = ii * N;
        a_slice[row + 0] = 1.0;
        a_slice[row + 1] = xx;
        a_slice[row + 2] = yy;
        a_slice[row + 3] = xx * yy;
        if (N == 9) {
            const x2 = xx * xx;
            const y2 = yy * yy;
            a_slice[row + 4] = x2;
            a_slice[row + 5] = y2;
            a_slice[row + 6] = x2 * yy;
            a_slice[row + 7] = xx * y2;
            a_slice[row + 8] = x2 * y2;
        }
        const b_row = ii * 3;
        b_slice[b_row + 0] = disp_u[ii];
        b_slice[b_row + 1] = disp_v[ii];
        b_slice[b_row + 2] = disp_w[ii];
    }

    const rank = lagomath.linsolve.solveLeastSquaresColPivQR(
        N,
        3,
        f64,
        num_pts,
        a_slice,
        b_slice,
        coeffs_out,
    ) catch return false;

    if (rank != N) {
        return false;
    }

    for (0..N) |rr| {
        for (0..3) |cc| {
            if (!std.math.isFinite(coeffs_out.mat[rr][cc])) {
                return false;
            }
        }
    }
    return true;
}
