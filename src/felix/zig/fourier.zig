// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const lagomath = @import("lagomath");
const interp_mod = @import("interp.zig");
const subset_mod = @import("subset.zig");

const ComplexF64 = extern struct {
    re: f64,
    im: f64,
};

const ComplexF32 = extern struct {
    re: f32,
    im: f32,
};

extern "c" fn felix_r2c_2d_f64(
    rows: usize,
    cols: usize,
    data_in: [*]const f64,
    data_out: [*]ComplexF64,
) c_int;

extern "c" fn felix_c2r_2d_f64(
    rows: usize,
    cols: usize,
    data_in: [*]const ComplexF64,
    data_out: [*]f64,
) c_int;

extern "c" fn felix_r2c_2d_f32(
    rows: usize,
    cols: usize,
    data_in: [*]const f32,
    data_out: [*]ComplexF32,
) c_int;

extern "c" fn felix_c2r_2d_f32(
    rows: usize,
    cols: usize,
    data_in: [*]const ComplexF32,
    data_out: [*]f32,
) c_int;

const Mat66 = lagomath.Mat(6, 6, f64);
const Vec6 = lagomath.Vec(6, f64);
const Mat22 = lagomath.Mat(2, 2, f64);
const Vec2 = lagomath.Vec(2, f64);

/// Precomputed LU factorization of A^T A for the fixed 3x3 neighborhood
/// design matrix A = [dx^2, dy^2, dx*dy, dx, dy, 1] with dx, dy in {-1, 0, 1}.
const QuadFitSolver = struct {
    design: [9][6]f64,
    ata_lu: lagomath.linsolve.LUStack(6, f64),

    fn init() QuadFitSolver {
        var design: [9][6]f64 = undefined;
        var row_idx: usize = 0;
        var dy_i: i32 = -1;
        while (dy_i <= 1) : (dy_i += 1) {
            var dx_i: i32 = -1;
            while (dx_i <= 1) : (dx_i += 1) {
                const dx: f64 = @floatFromInt(dx_i);
                const dy: f64 = @floatFromInt(dy_i);
                design[row_idx] = .{ dx * dx, dy * dy, dx * dy, dx, dy, 1.0 };
                row_idx += 1;
            }
        }

        var ata = Mat66.initZeros();
        for (0..6) |rr| {
            for (0..6) |cc| {
                var sum: f64 = 0.0;
                for (0..9) |kk| {
                    sum += design[kk][rr] * design[kk][cc];
                }
                ata.set(rr, cc, sum);
            }
        }

        const lu = lagomath.linsolve.factorLUStack(6, f64, ata) catch unreachable;
        return QuadFitSolver{
            .design = design,
            .ata_lu = lu,
        };
    }

    fn solvePeakOffset(self: *const QuadFitSolver, patch_z: [9]f64) [2]f64 {
        var atb = Vec6.initZeros();
        for (0..6) |rr| {
            var sum: f64 = 0.0;
            for (0..9) |kk| {
                sum += self.design[kk][rr] * patch_z[kk];
            }
            atb.set(rr, sum);
        }

        const coeffs = lagomath.linsolve.solveLUFactoredStack(6, f64, self.ata_lu, atb) catch {
            return .{ 0.0, 0.0 };
        };
        const aa = coeffs.get(0);
        const bb = coeffs.get(1);
        const cc = coeffs.get(2);
        const dd = coeffs.get(3);
        const ee = coeffs.get(4);

        var hess = Mat22.initZeros();
        hess.set(0, 0, 2.0 * aa);
        hess.set(0, 1, cc);
        hess.set(1, 0, cc);
        hess.set(1, 1, 2.0 * bb);

        var grad = Vec2.initZeros();
        grad.set(0, -dd);
        grad.set(1, -ee);

        const offset = lagomath.linsolve.solveLUStack(2, f64, hess, grad) catch {
            return .{ 0.0, 0.0 };
        };
        return .{ offset.get(0), offset.get(1) };
    }
};

pub const PeakResult = struct {
    peak_x: f64,
    peak_y: f64,
    max_val: f64,
};

inline fn halfOffset(size: usize) f64 {
    return @as(f64, @floatFromInt(size - 1)) * 0.5;
}

inline fn wrapIndex(coord: isize, size: usize) usize {
    const size_i: isize = @intCast(size);
    return @intCast(@mod(coord + size_i, size_i));
}

pub fn FftWorkspace(comptime Real: type) type {
    const ComplexT = if (Real == f64) ComplexF64 else ComplexF32;
    return struct {
        const Self = @This();

        size_x: usize,
        size_y: usize,
        n_complex: usize,
        ss_ref: subset_mod.Subset(Real, false),
        ss_def: subset_mod.Subset(Real, false),
        fft_ref: []ComplexT,
        fft_def: []ComplexT,
        cross_corr: []Real,
        quad_solver: QuadFitSolver,

        pub fn init(allocator: std.mem.Allocator, size_x: usize, size_y: usize) !Self {
            const n_complex = size_x / 2 + 1;
            var ss_ref = try subset_mod.Subset(Real, false).init(allocator, size_x, size_y);
            errdefer ss_ref.deinit(allocator);
            var ss_def = try subset_mod.Subset(Real, false).init(allocator, size_x, size_y);
            errdefer ss_def.deinit(allocator);

            const fft_ref = try allocator.alloc(ComplexT, size_y * n_complex);
            errdefer allocator.free(fft_ref);
            const fft_def = try allocator.alloc(ComplexT, size_y * n_complex);
            errdefer allocator.free(fft_def);
            const cross_corr = try allocator.alloc(Real, size_x * size_y);
            errdefer allocator.free(cross_corr);

            return Self{
                .size_x = size_x,
                .size_y = size_y,
                .n_complex = n_complex,
                .ss_ref = ss_ref,
                .ss_def = ss_def,
                .fft_ref = fft_ref,
                .fft_def = fft_def,
                .cross_corr = cross_corr,
                .quad_solver = QuadFitSolver.init(),
            };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.ss_ref.deinit(allocator);
            self.ss_def.deinit(allocator);
            allocator.free(self.fft_ref);
            allocator.free(self.fft_def);
            allocator.free(self.cross_corr);
        }

        pub fn correlate(self: *Self) void {
            if (Real == f64) {
                _ = felix_r2c_2d_f64(
                    self.size_y,
                    self.size_x,
                    self.ss_ref.vals.ptr,
                    self.fft_ref.ptr,
                );
                _ = felix_r2c_2d_f64(
                    self.size_y,
                    self.size_x,
                    self.ss_def.vals.ptr,
                    self.fft_def.ptr,
                );
            } else {
                _ = felix_r2c_2d_f32(
                    self.size_y,
                    self.size_x,
                    self.ss_ref.vals.ptr,
                    self.fft_ref.ptr,
                );
                _ = felix_r2c_2d_f32(
                    self.size_y,
                    self.size_x,
                    self.ss_def.vals.ptr,
                    self.fft_def.ptr,
                );
            }

            const total_c = self.size_y * self.n_complex;
            for (0..total_c) |ii| {
                const ref_re = self.fft_ref[ii].re;
                const ref_im = self.fft_ref[ii].im;
                const def_re = self.fft_def[ii].re;
                const def_im = self.fft_def[ii].im;
                // conj(ref) * def = (ref_re - i*ref_im) * (def_re + i*def_im)
                self.fft_def[ii].re = ref_re * def_re + ref_im * def_im;
                self.fft_def[ii].im = ref_re * def_im - ref_im * def_re;
            }

            if (Real == f64) {
                _ = felix_c2r_2d_f64(
                    self.size_y,
                    self.size_x,
                    self.fft_def.ptr,
                    self.cross_corr.ptr,
                );
            } else {
                _ = felix_c2r_2d_f32(
                    self.size_y,
                    self.size_x,
                    self.fft_def.ptr,
                    self.cross_corr.ptr,
                );
            }
        }

        pub fn getPeak(self: *const Self, subpx: bool) PeakResult {
            var max_val: f64 = -std.math.inf(f64);
            var x0: usize = 0;
            var y0: usize = 0;

            for (0..self.size_y) |yy| {
                const row_off = yy * self.size_x;
                for (0..self.size_x) |xx| {
                    const val: f64 = @floatCast(self.cross_corr[row_off + xx]);
                    if (val > max_val) {
                        max_val = val;
                        x0 = xx;
                        y0 = yy;
                    }
                }
            }

            const size_x_f: f64 = @floatFromInt(self.size_x);
            const size_y_f: f64 = @floatFromInt(self.size_y);
            const half_x = size_x_f * 0.5;
            const half_y = size_y_f * 0.5;

            if (!subpx) {
                const px: f64 = @floatFromInt(x0);
                const py: f64 = @floatFromInt(y0);
                return .{
                    .peak_x = if (px <= half_x) px else px - size_x_f,
                    .peak_y = if (py <= half_y) py else py - size_y_f,
                    .max_val = max_val,
                };
            }

            var patch_z: [9]f64 = undefined;
            var idx: usize = 0;
            var dy_i: isize = -1;
            while (dy_i <= 1) : (dy_i += 1) {
                const yw = wrapIndex(@as(isize, @intCast(y0)) + dy_i, self.size_y);
                var dx_i: isize = -1;
                while (dx_i <= 1) : (dx_i += 1) {
                    const xw = wrapIndex(@as(isize, @intCast(x0)) + dx_i, self.size_x);
                    var val: f64 = @floatCast(self.cross_corr[yw * self.size_x + xw]);
                    if (val <= 0.0) {
                        val = 1e-6;
                    }
                    patch_z[idx] = @log(val);
                    idx += 1;
                }
            }

            const offset = self.quad_solver.solvePeakOffset(patch_z);
            var peak_x = @as(f64, @floatFromInt(x0)) + offset[0];
            var peak_y = @as(f64, @floatFromInt(y0)) + offset[1];
            if (peak_x > half_x) {
                peak_x -= size_x_f;
            }
            if (peak_y > half_y) {
                peak_y -= size_y_f;
            }
            return .{
                .peak_x = peak_x,
                .peak_y = peak_y,
                .max_val = max_val,
            };
        }

        pub fn zeroNormRefCentered(
            self: *Self,
            ss_size_x: usize,
            ss_size_y: usize,
        ) bool {
            const win_half_x: isize = @intCast(self.size_x / 2);
            const win_half_y: isize = @intCast(self.size_y / 2);
            const ss_half_x: isize = @intCast(ss_size_x / 2);
            const ss_half_y: isize = @intCast(ss_size_y / 2);
            const ss_end_x: isize = @as(isize, @intCast(ss_size_x)) - ss_half_x;
            const ss_end_y: isize = @as(isize, @intCast(ss_size_y)) - ss_half_y;

            var mean: f64 = 0.0;
            var count: usize = 0;
            var row: isize = -ss_half_y;
            while (row < ss_end_y) : (row += 1) {
                const yy: usize = @intCast(win_half_y + row);
                var col: isize = -ss_half_x;
                while (col < ss_end_x) : (col += 1) {
                    const xx: usize = @intCast(win_half_x + col);
                    mean += @floatCast(self.ss_ref.vals[yy * self.size_x + xx]);
                    count += 1;
                }
            }
            const inv_count = 1.0 / @as(f64, @floatFromInt(count));
            mean *= inv_count;

            var variance: f64 = 0.0;
            row = -ss_half_y;
            while (row < ss_end_y) : (row += 1) {
                const yy: usize = @intCast(win_half_y + row);
                var col: isize = -ss_half_x;
                while (col < ss_end_x) : (col += 1) {
                    const xx: usize = @intCast(win_half_x + col);
                    const raw_v: f64 = @floatCast(self.ss_ref.vals[yy * self.size_x + xx]);
                    const delta = raw_v - mean;
                    variance += delta * delta;
                }
            }
            const std_dev = @sqrt(variance * inv_count);
            if (std_dev < 1e-10) {
                return false;
            }
            const inv_std = 1.0 / std_dev;

            row = -ss_half_y;
            while (row < ss_end_y) : (row += 1) {
                const yy: usize = @intCast(win_half_y + row);
                var col: isize = -ss_half_x;
                while (col < ss_end_x) : (col += 1) {
                    const xx: usize = @intCast(win_half_x + col);
                    const idx = yy * self.size_x + xx;
                    const raw_v: f64 = @floatCast(self.ss_ref.vals[idx]);
                    const normed = (raw_v - mean) * inv_std;
                    self.ss_ref.vals[idx] = @floatCast(normed);
                }
            }
            return true;
        }

        fn zeroNormDefFromCenteredPatch(
            self: *Self,
            patch_size_x: usize,
            patch_size_y: usize,
        ) bool {
            const win_half_x: isize = @intCast(self.size_x / 2);
            const win_half_y: isize = @intCast(self.size_y / 2);
            const patch_half_x: isize = @intCast(patch_size_x / 2);
            const patch_half_y: isize = @intCast(patch_size_y / 2);
            const patch_end_x: isize = @as(isize, @intCast(patch_size_x)) - patch_half_x;
            const patch_end_y: isize = @as(isize, @intCast(patch_size_y)) - patch_half_y;

            var mean: f64 = 0.0;
            var count: usize = 0;
            var row: isize = -patch_half_y;
            while (row < patch_end_y) : (row += 1) {
                const yy: usize = @intCast(win_half_y + row);
                var col: isize = -patch_half_x;
                while (col < patch_end_x) : (col += 1) {
                    const xx: usize = @intCast(win_half_x + col);
                    mean += @floatCast(self.ss_def.vals[yy * self.size_x + xx]);
                    count += 1;
                }
            }
            const inv_count = 1.0 / @as(f64, @floatFromInt(count));
            mean *= inv_count;

            var variance: f64 = 0.0;
            row = -patch_half_y;
            while (row < patch_end_y) : (row += 1) {
                const yy: usize = @intCast(win_half_y + row);
                var col: isize = -patch_half_x;
                while (col < patch_end_x) : (col += 1) {
                    const xx: usize = @intCast(win_half_x + col);
                    const raw_v: f64 = @floatCast(self.ss_def.vals[yy * self.size_x + xx]);
                    const delta = raw_v - mean;
                    variance += delta * delta;
                }
            }
            const std_dev = @sqrt(variance * inv_count);
            if (std_dev < 1e-10) {
                return false;
            }
            const inv_std = 1.0 / std_dev;

            for (self.ss_def.vals) |*val| {
                const normed = (@as(f64, @floatCast(val.*)) - mean) * inv_std;
                val.* = @floatCast(normed);
            }
            return true;
        }

        pub fn zeroNormDefFull(self: *Self) bool {
            const total = self.size_x * self.size_y;
            const inv_n = 1.0 / @as(f64, @floatFromInt(total));
            var mean: f64 = 0.0;
            for (self.ss_def.vals) |val| {
                mean += @floatCast(val);
            }
            mean *= inv_n;

            var variance: f64 = 0.0;
            for (self.ss_def.vals) |val| {
                const diff = @as(f64, @floatCast(val)) - mean;
                variance += diff * diff;
            }
            const std_dev = @sqrt(variance * inv_n);
            if (std_dev < 1e-10) {
                return false;
            }
            const inv_std = 1.0 / std_dev;
            for (self.ss_def.vals) |*val| {
                const raw_v: f64 = @floatCast(val.*);
                val.* = @floatCast((raw_v - mean) * inv_std);
            }
            return true;
        }

        pub fn fillRefSubsetAtCentre(
            self: *Self,
            comptime InterpF: type,
            cx: f64,
            cy: f64,
            ss_size_x: usize,
            ss_size_y: usize,
            interp_ref: *const interp_mod.Interpolator(InterpF),
        ) void {
            const px_hori: isize = @intCast(interp_ref.pxHori());
            const px_vert: isize = @intCast(interp_ref.pxVert());
            const win_half_x = halfOffset(self.size_x);
            const win_half_y = halfOffset(self.size_y);
            const ss_half_x = halfOffset(ss_size_x);
            const ss_half_y = halfOffset(ss_size_y);
            const win_origin_x = win_half_x - ss_half_x;
            const win_origin_y = win_half_y - ss_half_y;

            @memset(self.ss_ref.vals, 0);

            for (0..ss_size_y) |rr| {
                const px_y = (cy - ss_half_y) + @as(f64, @floatFromInt(rr));
                const ipx_y: isize = @intFromFloat(@round(px_y));
                const target_y: usize = @intFromFloat(
                    @round(win_origin_y + @as(f64, @floatFromInt(rr))),
                );
                for (0..ss_size_x) |cc| {
                    const px_x = (cx - ss_half_x) + @as(f64, @floatFromInt(cc));
                    const ipx_x: isize = @intFromFloat(@round(px_x));
                    const target_x: usize = @intFromFloat(
                        @round(win_origin_x + @as(f64, @floatFromInt(cc))),
                    );
                    const idx_win = target_y * self.size_x + target_x;
                    if (ipx_x < 0 or ipx_x >= px_hori or ipx_y < 0 or ipx_y >= px_vert) {
                        self.ss_ref.vals[idx_win] = 0;
                    } else {
                        self.ss_ref.vals[idx_win] = @floatCast(
                            interp_ref.eval(@floatCast(px_x), @floatCast(px_y)),
                        );
                    }
                }
            }
        }

        pub fn singleWindowFftccPeakCentre(
            self: *Self,
            comptime InterpF: type,
            cx: f64,
            cy: f64,
            offset_x: f64,
            offset_y: f64,
            ss_size_x: usize,
            ss_size_y: usize,
            interp_ref: *const interp_mod.Interpolator(InterpF),
            interp_def: *const interp_mod.Interpolator(InterpF),
        ) PeakResult {
            const px_hori: isize = @intCast(interp_def.pxHori());
            const px_vert: isize = @intCast(interp_def.pxVert());
            const win_half_x = halfOffset(self.size_x);
            const win_half_y = halfOffset(self.size_y);
            const ss_half_x = halfOffset(ss_size_x);
            const ss_half_y = halfOffset(ss_size_y);
            const win_origin_x = win_half_x - ss_half_x;
            const win_origin_y = win_half_y - ss_half_y;

            @memset(self.ss_ref.vals, 0);

            for (0..ss_size_y) |rr| {
                const px_y = (cy - ss_half_y) + @as(f64, @floatFromInt(rr));
                const ipx_y: isize = @intFromFloat(@round(px_y));
                const target_y: usize = @intFromFloat(
                    @round(win_origin_y + @as(f64, @floatFromInt(rr))),
                );
                for (0..ss_size_x) |cc| {
                    const px_x = (cx - ss_half_x) + @as(f64, @floatFromInt(cc));
                    const ipx_x: isize = @intFromFloat(@round(px_x));
                    const target_x: usize = @intFromFloat(
                        @round(win_origin_x + @as(f64, @floatFromInt(cc))),
                    );
                    const idx_win = target_y * self.size_x + target_x;
                    if (ipx_x < 0 or ipx_x >= px_hori or ipx_y < 0 or ipx_y >= px_vert) {
                        self.ss_ref.vals[idx_win] = 0;
                    } else {
                        self.ss_ref.vals[idx_win] = @floatCast(
                            interp_ref.eval(@floatCast(px_x), @floatCast(px_y)),
                        );
                    }
                }
            }

            const def_origin_x = cx - win_half_x + offset_x;
            const def_origin_y = cy - win_half_y + offset_y;
            var count: usize = 0;
            for (0..self.size_y) |yy| {
                const px_y = def_origin_y + @as(f64, @floatFromInt(yy));
                for (0..self.size_x) |xx| {
                    const px_x = def_origin_x + @as(f64, @floatFromInt(xx));
                    self.ss_def.vals[count] = @floatCast(
                        interp_def.eval(@floatCast(px_x), @floatCast(px_y)),
                    );
                    count += 1;
                }
            }

            const normed_ref = self.zeroNormRefCentered(ss_size_x, ss_size_y);
            const normed_def = self.zeroNormDefFromCenteredPatch(ss_size_x, ss_size_y);

            if (normed_ref and normed_def) {
                self.correlate();
                return self.getPeak(true);
            }
            return .{ .peak_x = 0.0, .peak_y = 0.0, .max_val = 0.0 };
        }
    };
}
