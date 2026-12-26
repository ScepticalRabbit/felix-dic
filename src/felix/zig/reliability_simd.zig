// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const lagomath = @import("lagomath");
const buildconfig = @import("buildconfig.zig");
const config = @import("config.zig");
const interp_mod = @import("interp.zig");
const multiwindow_mod = @import("multiwindow.zig");
const optimizer_mod = @import("optimizer.zig");
const parachunkexec = @import("parachunkexec.zig");
const results_mod = @import("results.zig");
const rg_mod = @import("reliability_scalar.zig");
const scans = @import("scans.zig");
const shapefunc = @import("shapefunc.zig");
const stereo_mod = @import("stereo.zig");
const subset_mod = @import("subset.zig");

pub const W: comptime_int = buildconfig.RgSimdWidth;
const VecWF = @Vector(W, f64);
const VecWU = @Vector(W, usize);
const VecWB = @Vector(W, bool);

const InterpDerivsW = struct {
    val: VecWF,
    dx: VecWF,
    dy: VecWF,
};

inline fn basisW(tt: VecWF) [4]VecWF {
    const one: VecWF = @splat(1.0);
    const inv6: VecWF = @splat(1.0 / 6.0);
    const two3: VecWF = @splat(2.0 / 3.0);
    const half: VecWF = @splat(0.5);
    const one_m_t = one - tt;
    const t_sq = tt * tt;
    const t_cu = t_sq * tt;
    return .{
        inv6 * one_m_t * one_m_t * one_m_t,
        two3 - t_sq + half * t_cu,
        inv6 * (one + @as(VecWF, @splat(3.0)) * (tt + t_sq - t_cu)),
        inv6 * t_cu,
    };
}

inline fn basisDerivW(tt: VecWF) [4]VecWF {
    const one: VecWF = @splat(1.0);
    const half: VecWF = @splat(0.5);
    const one_m_t = one - tt;
    const t_sq = tt * tt;
    return .{
        @as(VecWF, @splat(-0.5)) * one_m_t * one_m_t,
        @as(VecWF, @splat(1.5)) * t_sq - @as(VecWF, @splat(2.0)) * tt,
        half + tt - @as(VecWF, @splat(1.5)) * t_sq,
        half * t_sq,
    };
}

inline fn evalBsplineW(
    bs: *const interp_mod.Bspline,
    subpx_x: VecWF,
    subpx_y: VecWF,
) VecWF {
    const zero: VecWF = @splat(0.0);
    const max_x: VecWF = @splat(@as(f64, @floatFromInt(bs.px_hori - 1)));
    const max_y: VecWF = @splat(@as(f64, @floatFromInt(bs.px_vert - 1)));

    const clamped_x = @min(@max(subpx_x, zero), max_x);
    const clamped_y = @min(@max(subpx_y, zero), max_y);

    const ix_base_v: VecWU = @intFromFloat(clamped_x);
    const iy_base_v: VecWU = @intFromFloat(clamped_y);
    const tx = clamped_x - @as(VecWF, @floatFromInt(ix_base_v));
    const ty = clamped_y - @as(VecWF, @floatFromInt(iy_base_v));

    const bx = basisW(tx);
    const by = basisW(ty);

    const stride = bs.padded_hori;
    const coeffs = bs.coeff_padded;
    const ix_arr: [W]usize = ix_base_v;
    const iy_arr: [W]usize = iy_base_v;

    var base_offs: [W]usize = undefined;
    inline for (0..W) |ll| {
        base_offs[ll] = (iy_arr[ll] + 1) * stride + (ix_arr[ll] + 1);
    }

    var total: VecWF = @splat(0.0);
    inline for (0..4) |rr| {
        var row_acc: VecWF = @splat(0.0);
        const row_off = rr * stride;
        inline for (0..4) |cc| {
            var c_arr: [W]f64 = undefined;
            inline for (0..W) |ll| {
                c_arr[ll] = coeffs[base_offs[ll] + row_off + cc];
            }
            const c_vec: VecWF = c_arr;
            row_acc = @mulAdd(VecWF, c_vec, bx[cc], row_acc);
        }
        total = @mulAdd(VecWF, row_acc, by[rr], total);
    }
    return total;
}

inline fn evalAndDerivsBsplineW(
    bs: *const interp_mod.Bspline,
    subpx_x: VecWF,
    subpx_y: VecWF,
) InterpDerivsW {
    const zero: VecWF = @splat(0.0);
    const max_x: VecWF = @splat(@as(f64, @floatFromInt(bs.px_hori - 1)));
    const max_y: VecWF = @splat(@as(f64, @floatFromInt(bs.px_vert - 1)));

    const clamped_x = @min(@max(subpx_x, zero), max_x);
    const clamped_y = @min(@max(subpx_y, zero), max_y);

    const ix_base_v: VecWU = @intFromFloat(clamped_x);
    const iy_base_v: VecWU = @intFromFloat(clamped_y);
    const tx = clamped_x - @as(VecWF, @floatFromInt(ix_base_v));
    const ty = clamped_y - @as(VecWF, @floatFromInt(iy_base_v));

    const bx = basisW(tx);
    const by = basisW(ty);
    const dbx = basisDerivW(tx);
    const dby = basisDerivW(ty);

    const stride = bs.padded_hori;
    const coeffs = bs.coeff_padded;
    const ix_arr: [W]usize = ix_base_v;
    const iy_arr: [W]usize = iy_base_v;

    var base_offs: [W]usize = undefined;
    inline for (0..W) |ll| {
        base_offs[ll] = (iy_arr[ll] + 1) * stride + (ix_arr[ll] + 1);
    }

    var val: VecWF = @splat(0.0);
    var dx: VecWF = @splat(0.0);
    var dy: VecWF = @splat(0.0);
    inline for (0..4) |rr| {
        var row_v: VecWF = @splat(0.0);
        var row_dx: VecWF = @splat(0.0);
        const row_off = rr * stride;
        inline for (0..4) |cc| {
            var c_arr: [W]f64 = undefined;
            inline for (0..W) |ll| {
                c_arr[ll] = coeffs[base_offs[ll] + row_off + cc];
            }
            const c_vec: VecWF = c_arr;
            row_v = @mulAdd(VecWF, c_vec, bx[cc], row_v);
            row_dx = @mulAdd(VecWF, c_vec, dbx[cc], row_dx);
        }
        val = @mulAdd(VecWF, row_v, by[rr], val);
        dx = @mulAdd(VecWF, row_dx, by[rr], dx);
        dy = @mulAdd(VecWF, row_v, dby[rr], dy);
    }
    return .{ .val = val, .dx = dx, .dy = dy };
}

inline fn evalW(
    interp: *const interp_mod.Interpolator,
    subpx_x: VecWF,
    subpx_y: VecWF,
) VecWF {
    return switch (interp.*) {
        .bspline => |*bs| evalBsplineW(bs, subpx_x, subpx_y),
        .hermite => |*hm| blk: {
            const x_arr: [W]f64 = subpx_x;
            const y_arr: [W]f64 = subpx_y;
            var out: [W]f64 = undefined;
            inline for (0..W) |ll| {
                out[ll] = hm.eval(x_arr[ll], y_arr[ll]);
            }
            break :blk out;
        },
    };
}

inline fn evalAndDerivsW(
    interp: *const interp_mod.Interpolator,
    subpx_x: VecWF,
    subpx_y: VecWF,
) InterpDerivsW {
    return switch (interp.*) {
        .bspline => |*bs| evalAndDerivsBsplineW(bs, subpx_x, subpx_y),
        .hermite => |*hm| blk: {
            const x_arr: [W]f64 = subpx_x;
            const y_arr: [W]f64 = subpx_y;
            var v_arr: [W]f64 = undefined;
            var dx_arr: [W]f64 = undefined;
            var dy_arr: [W]f64 = undefined;
            inline for (0..W) |ll| {
                const res = hm.evalAndDerivs(x_arr[ll], y_arr[ll]);
                v_arr[ll] = res.f;
                dx_arr[ll] = res.dfdx;
                dy_arr[ll] = res.dfdy;
            }
            break :blk .{ .val = v_arr, .dx = dx_arr, .dy = dy_arr };
        },
    };
}

inline fn isOutOfFrame(
    policy: config.OutOfFramePolicy,
    cx: f64,
    cy: f64,
    init_u: f64,
    init_v: f64,
    half_x: f64,
    half_y: f64,
    img_w: f64,
    img_h: f64,
) bool {
    const px = cx + init_u;
    const py = cy + init_v;
    return switch (policy) {
        .none => false,
        .skip_centre => px < 0.0 or px > (img_w - 1.0) or
            py < 0.0 or py > (img_h - 1.0),
        .skip_full_subset => px < half_x or px > (img_w - 1.0 - half_x) or
            py < half_y or py > (img_h - 1.0 - half_y),
    };
}

const OptimizerSimdW = struct {
    shape_func: config.ShapeFunc,
    corr_crit: config.CorrCrit,
    max_iter: i32,
    precision: f64,
    threshold: f64,
    num_px: usize,
    num_params: usize,
    local_x: []f64,
    local_y: []f64,
    f_vals: []VecWF,
    f_dx: []VecWF,
    f_dy: []VecWF,
    g_vals: []VecWF,
    sd: []VecWF,

    fn init(
        allocator: std.mem.Allocator,
        shape_func: config.ShapeFunc,
        corr_crit: config.CorrCrit,
        max_iter: i32,
        precision: f64,
        threshold: f64,
        size_x: usize,
        size_y: usize,
    ) !OptimizerSimdW {
        const num_px = size_x * size_y;
        const num_params = config.numShapeParams(shape_func);

        const local_x = try allocator.alloc(f64, num_px);
        errdefer allocator.free(local_x);
        const local_y = try allocator.alloc(f64, num_px);
        errdefer allocator.free(local_y);
        const f_vals = try allocator.alloc(VecWF, num_px);
        errdefer allocator.free(f_vals);
        const f_dx = try allocator.alloc(VecWF, num_px);
        errdefer allocator.free(f_dx);
        const f_dy = try allocator.alloc(VecWF, num_px);
        errdefer allocator.free(f_dy);
        const g_vals = try allocator.alloc(VecWF, num_px);
        errdefer allocator.free(g_vals);
        const sd = try allocator.alloc(VecWF, num_params * num_px);
        errdefer allocator.free(sd);

        const half_x = @as(f64, @floatFromInt(size_x / 2));
        const half_y = @as(f64, @floatFromInt(size_y / 2));
        for (0..size_y) |yy| {
            const ly = @as(f64, @floatFromInt(yy)) - half_y;
            for (0..size_x) |xx| {
                const idx = yy * size_x + xx;
                local_x[idx] = @as(f64, @floatFromInt(xx)) - half_x;
                local_y[idx] = ly;
            }
        }

        return .{
            .shape_func = shape_func,
            .corr_crit = corr_crit,
            .max_iter = max_iter,
            .precision = precision,
            .threshold = threshold,
            .num_px = num_px,
            .num_params = num_params,
            .local_x = local_x,
            .local_y = local_y,
            .f_vals = f_vals,
            .f_dx = f_dx,
            .f_dy = f_dy,
            .g_vals = g_vals,
            .sd = sd,
        };
    }

    fn deinit(self: *OptimizerSimdW, allocator: std.mem.Allocator) void {
        allocator.free(self.local_x);
        allocator.free(self.local_y);
        allocator.free(self.f_vals);
        allocator.free(self.f_dx);
        allocator.free(self.f_dy);
        allocator.free(self.g_vals);
        allocator.free(self.sd);
    }

    inline fn warpScalar(
        comptime SHAPE: config.ShapeFunc,
        lx: f64,
        ly: f64,
        p: []const f64,
    ) [2]f64 {
        if (comptime SHAPE == .rigid) {
            return .{ lx + p[0], ly + p[1] };
        } else if (comptime SHAPE == .affine) {
            return .{
                lx + p[0] + p[2] * lx + p[3] * ly,
                ly + p[1] + p[4] * lx + p[5] * ly,
            };
        } else {
            const lx2 = lx * lx;
            const ly2 = ly * ly;
            const lxy = lx * ly;
            return .{
                lx + p[0] + p[2] * lx + p[3] * ly + p[6] * lx2 + p[7] * lxy + p[8] * ly2,
                ly + p[1] + p[4] * lx + p[5] * ly + p[9] * lx2 + p[10] * lxy + p[11] * ly2,
            };
        }
    }

    fn evalLaneCost(
        self: *const OptimizerSimdW,
        comptime SHAPE: config.ShapeFunc,
        ll: usize,
        cx: f64,
        cy: f64,
        f_mean_l: f64,
        f_var_l: f64,
        f_norm_l: f64,
        p_arr: []const f64,
        interp_def: *const interp_mod.Interpolator,
    ) f64 {
        const num_px = self.num_px;
        var g_sum: f64 = 0.0;
        var g_sq_sum: f64 = 0.0;
        for (0..num_px) |pp| {
            const wp = warpScalar(SHAPE, self.local_x[pp], self.local_y[pp], p_arr);
            const g_val = interp_def.eval(cx + wp[0], cy + wp[1]);
            g_sum += g_val;
            g_sq_sum += g_val * g_val;
        }
        const n_f = @as(f64, @floatFromInt(num_px));
        const g_mean: f64 = switch (self.corr_crit) {
            .znssd => g_sum / n_f,
            .nssd, .ssd => 0.0,
        };
        const g_var: f64 = switch (self.corr_crit) {
            .znssd => @max(g_sq_sum - g_sum * g_mean, 0.0),
            .nssd => @max(g_sq_sum, 0.0),
            .ssd => 1.0,
        };
        const g_norm: f64 = switch (self.corr_crit) {
            .znssd, .nssd => @sqrt(g_var),
            .ssd => 1.0,
        };
        if (self.corr_crit != .ssd and g_norm <= 1e-15) {
            return std.math.nan(f64);
        }
        const ratio: f64 = switch (self.corr_crit) {
            .znssd, .nssd => f_norm_l / g_norm,
            .ssd => 1.0,
        };
        var ssd: f64 = 0.0;
        for (0..num_px) |pp| {
            const wp = warpScalar(SHAPE, self.local_x[pp], self.local_y[pp], p_arr);
            const g_val = interp_def.eval(cx + wp[0], cy + wp[1]);
            const f_lanes: [W]f64 = self.f_vals[pp];
            const r = (f_lanes[ll] - f_mean_l) - ratio * (g_val - g_mean);
            ssd += r * r;
        }
        return switch (self.corr_crit) {
            .znssd, .nssd => 1.0 - 0.5 * (ssd / @max(f_var_l, 1e-15)),
            .ssd => ssd,
        };
    }

    fn solveBatchWithParams(
        self: *OptimizerSimdW,
        cx_arr: [W]f64,
        cy_arr: [W]f64,
        init_p: [W][optimizer_mod.MAX_PARAMS]f64,
        interp_ref: *const interp_mod.Interpolator,
        interp_def: *const interp_mod.Interpolator,
    ) [W]optimizer_mod.OptResult {
        return switch (self.shape_func) {
            .rigid => self.solveBatchShape(
                .rigid,
                cx_arr,
                cy_arr,
                init_p,
                interp_ref,
                interp_def,
            ),
            .affine => self.solveBatchShape(
                .affine,
                cx_arr,
                cy_arr,
                init_p,
                interp_ref,
                interp_def,
            ),
            .quad => self.solveBatchShape(
                .quad,
                cx_arr,
                cy_arr,
                init_p,
                interp_ref,
                interp_def,
            ),
        };
    }

    fn solveBatchShape(
        self: *OptimizerSimdW,
        comptime SHAPE: config.ShapeFunc,
        cx_arr: [W]f64,
        cy_arr: [W]f64,
        init_p: [W][optimizer_mod.MAX_PARAMS]f64,
        interp_ref: *const interp_mod.Interpolator,
        interp_def: *const interp_mod.Interpolator,
    ) [W]optimizer_mod.OptResult {
        const N = comptime config.numShapeParams(SHAPE);
        const num_px = self.num_px;
        const n_f: VecWF = @splat(@as(f64, @floatFromInt(num_px)));
        const zero: VecWF = @splat(0.0);
        const eps: VecWF = @splat(1e-15);

        const cx_v: VecWF = cx_arr;
        const cy_v: VecWF = cy_arr;

        var f_sum: VecWF = zero;
        var f_sq_sum: VecWF = zero;
        for (0..num_px) |pp| {
            const lx_v: VecWF = @splat(self.local_x[pp]);
            const ly_v: VecWF = @splat(self.local_y[pp]);
            const sample = evalAndDerivsW(interp_ref, cx_v + lx_v, cy_v + ly_v);
            self.f_vals[pp] = sample.val;
            self.f_dx[pp] = sample.dx;
            self.f_dy[pp] = sample.dy;
            f_sum += sample.val;
            f_sq_sum = @mulAdd(VecWF, sample.val, sample.val, f_sq_sum);
        }

        const f_mean: VecWF = switch (self.corr_crit) {
            .znssd => f_sum / n_f,
            .nssd, .ssd => zero,
        };
        const f_var: VecWF = switch (self.corr_crit) {
            .znssd => @max(f_sq_sum - f_sum * f_mean, zero),
            .nssd => @max(f_sq_sum, zero),
            .ssd => @splat(1.0),
        };
        const f_norm: VecWF = switch (self.corr_crit) {
            .znssd, .nssd => @sqrt(f_var),
            .ssd => @splat(1.0),
        };
        const valid_ref_mask: VecWB = (f_sum != zero) & (f_norm > eps);

        var hess: [N][N]VecWF = undefined;
        inline for (0..N) |rr| {
            inline for (0..N) |cc| {
                hess[rr][cc] = zero;
            }
        }

        for (0..num_px) |pp| {
            const dx_v = self.f_dx[pp];
            const dy_v = self.f_dy[pp];
            const lx_v: VecWF = @splat(self.local_x[pp]);
            const ly_v: VecWF = @splat(self.local_y[pp]);

            var sd_px: [N]VecWF = undefined;
            if (comptime SHAPE == .rigid) {
                sd_px[0] = dx_v;
                sd_px[1] = dy_v;
            } else if (comptime SHAPE == .affine) {
                sd_px[0] = dx_v;
                sd_px[1] = dy_v;
                sd_px[2] = dx_v * lx_v;
                sd_px[3] = dx_v * ly_v;
                sd_px[4] = dy_v * lx_v;
                sd_px[5] = dy_v * ly_v;
            } else {
                const lx2 = lx_v * lx_v;
                const ly2 = ly_v * ly_v;
                const lxy = lx_v * ly_v;
                sd_px[0] = dx_v;
                sd_px[1] = dy_v;
                sd_px[2] = dx_v * lx_v;
                sd_px[3] = dx_v * ly_v;
                sd_px[4] = dy_v * lx_v;
                sd_px[5] = dy_v * ly_v;
                sd_px[6] = dx_v * lx2;
                sd_px[7] = dx_v * lxy;
                sd_px[8] = dx_v * ly2;
                sd_px[9] = dy_v * lx2;
                sd_px[10] = dy_v * lxy;
                sd_px[11] = dy_v * ly2;
            }

            inline for (0..N) |rr| {
                self.sd[rr * num_px + pp] = sd_px[rr];
                inline for (rr..N) |cc| {
                    hess[rr][cc] = @mulAdd(VecWF, sd_px[rr], sd_px[cc], hess[rr][cc]);
                }
            }
        }

        const FactoredHess = union(enum) {
            chol: lagomath.linsolve.CholeskyStack(N, f64),
            lu: lagomath.linsolve.LUStack(N, f64),
            invalid,
        };
        var factors: [W]FactoredHess = @splat(.invalid);

        var active_arr: [W]bool = valid_ref_mask;
        for (0..W) |ll| {
            if (!active_arr[ll]) continue;
            var h_mat = lagomath.Mat(N, N, f64).initZeros();
            inline for (0..N) |rr| {
                inline for (rr..N) |cc| {
                    const h_lanes: [W]f64 = hess[rr][cc];
                    h_mat.mat[rr][cc] = h_lanes[ll];
                    h_mat.mat[cc][rr] = h_lanes[ll];
                }
            }
            if (lagomath.linsolve.factorCholeskyStack(N, f64, h_mat)) |cf| {
                factors[ll] = .{ .chol = cf };
            } else |_| if (lagomath.linsolve.factorLUStack(N, f64, h_mat)) |lf| {
                factors[ll] = .{ .lu = lf };
            } else |_| {
                active_arr[ll] = false;
            }
        }

        var p_vec: [N]VecWF = @splat(zero);
        inline for (0..N) |kk| {
            var lane_vals: [W]f64 = undefined;
            inline for (0..W) |ll| {
                lane_vals[ll] = init_p[ll][kk];
            }
            p_vec[kk] = lane_vals;
        }

        const f_mean_lanes: [W]f64 = f_mean;
        const f_var_lanes: [W]f64 = f_var;
        const f_norm_lanes: [W]f64 = f_norm;

        var iters: [W]i32 = @splat(0);
        var conv_arr: [W]bool = @splat(false);
        var final_cost: [W]f64 = @splat(0.0);
        var last_xtol: [W]f64 = @splat(0.0);
        var last_ftol: [W]f64 = @splat(0.0);
        var prev_cost: [W]f64 = @splat(0.0);
        var has_prev: [W]bool = @splat(false);
        var prev_p: [W][N]f64 = undefined;
        var prev_dp: [W][N]f64 = undefined;

        const max_iter: usize = @intCast(self.max_iter);
        for (0..max_iter) |iter| {
            var any_active = false;
            inline for (0..W) |ll| {
                if (active_arr[ll]) any_active = true;
            }
            if (!any_active) break;

            var g_sum: VecWF = zero;
            var g_sq_sum: VecWF = zero;
            for (0..num_px) |pp| {
                const lx_v: VecWF = @splat(self.local_x[pp]);
                const ly_v: VecWF = @splat(self.local_y[pp]);

                var wx: VecWF = undefined;
                var wy: VecWF = undefined;
                if (comptime SHAPE == .rigid) {
                    wx = cx_v + lx_v + p_vec[0];
                    wy = cy_v + ly_v + p_vec[1];
                } else if (comptime SHAPE == .affine) {
                    wx = cx_v + lx_v + p_vec[0] + p_vec[2] * lx_v + p_vec[3] * ly_v;
                    wy = cy_v + ly_v + p_vec[1] + p_vec[4] * lx_v + p_vec[5] * ly_v;
                } else {
                    const lx2 = lx_v * lx_v;
                    const ly2 = ly_v * ly_v;
                    const lxy = lx_v * ly_v;
                    wx = cx_v + lx_v + p_vec[0] +
                        p_vec[2] * lx_v + p_vec[3] * ly_v +
                        p_vec[6] * lx2 + p_vec[7] * lxy + p_vec[8] * ly2;
                    wy = cy_v + ly_v + p_vec[1] +
                        p_vec[4] * lx_v + p_vec[5] * ly_v +
                        p_vec[9] * lx2 + p_vec[10] * lxy + p_vec[11] * ly2;
                }

                const g_v = evalW(interp_def, wx, wy);
                self.g_vals[pp] = g_v;
                g_sum += g_v;
                g_sq_sum = @mulAdd(VecWF, g_v, g_v, g_sq_sum);
            }

            const g_mean: VecWF = switch (self.corr_crit) {
                .znssd => g_sum / n_f,
                .nssd, .ssd => zero,
            };
            const g_var: VecWF = switch (self.corr_crit) {
                .znssd => @max(g_sq_sum - g_sum * g_mean, zero),
                .nssd => @max(g_sq_sum, zero),
                .ssd => @splat(1.0),
            };
            const g_norm: VecWF = switch (self.corr_crit) {
                .znssd, .nssd => @sqrt(g_var),
                .ssd => @splat(1.0),
            };
            const safe_g_norm = @select(f64, g_norm > eps, g_norm, @as(VecWF, @splat(1.0)));
            const ratio: VecWF = switch (self.corr_crit) {
                .znssd, .nssd => f_norm / safe_g_norm,
                .ssd => @splat(1.0),
            };

            var grad: [N]VecWF = @splat(zero);
            var ssd_v: VecWF = zero;
            for (0..num_px) |pp| {
                const f_c = self.f_vals[pp] - f_mean;
                const g_c = self.g_vals[pp] - g_mean;
                const resid = f_c - ratio * g_c;
                ssd_v = @mulAdd(VecWF, resid, resid, ssd_v);
                inline for (0..N) |kk| {
                    grad[kk] = @mulAdd(VecWF, self.sd[kk * num_px + pp], resid, grad[kk]);
                }
            }

            const cost_v: VecWF = switch (self.corr_crit) {
                .znssd, .nssd => @as(VecWF, @splat(1.0)) -
                    @as(VecWF, @splat(0.5)) * (ssd_v / @max(f_var, eps)),
                .ssd => ssd_v,
            };
            var cost_lanes: [W]f64 = cost_v;
            const g_norm_lanes: [W]f64 = g_norm;

            var p_lanes: [N][W]f64 = undefined;
            var grad_lanes: [N][W]f64 = undefined;
            inline for (0..N) |kk| {
                p_lanes[kk] = p_vec[kk];
                grad_lanes[kk] = grad[kk];
            }

            for (0..W) |ll| {
                if (!active_arr[ll]) continue;

                if (has_prev[ll]) {
                    const ftol = @abs(cost_lanes[ll] - prev_cost[ll]) /
                        (@abs(prev_cost[ll]) + 1e-10);
                    last_ftol[ll] = ftol;
                    if (std.math.isFinite(cost_lanes[ll]) and
                        last_xtol[ll] < self.precision and
                        ftol < self.precision)
                    {
                        final_cost[ll] = cost_lanes[ll];
                        conv_arr[ll] = true;
                        active_arr[ll] = false;
                        continue;
                    }

                    const worsened = if (self.corr_crit == .ssd)
                        (!std.math.isFinite(cost_lanes[ll]) or
                            cost_lanes[ll] > prev_cost[ll] + 1e-12)
                    else
                        (!std.math.isFinite(cost_lanes[ll]) or
                            cost_lanes[ll] < prev_cost[ll] - 1e-12);

                    if (worsened) {
                        var scaled_dp = prev_dp[ll];
                        var trial_p: [N]f64 = undefined;
                        var best_p = prev_p[ll];
                        var best_cost = prev_cost[ll];
                        var bt: usize = 0;
                        while (bt < 8) : (bt += 1) {
                            inline for (0..N) |kk| {
                                scaled_dp[kk] *= 0.5;
                            }
                            shapefunc.composeInverse(SHAPE, &prev_p[ll], &scaled_dp, &trial_p);
                            const tc = self.evalLaneCost(
                                SHAPE,
                                ll,
                                cx_arr[ll],
                                cy_arr[ll],
                                f_mean_lanes[ll],
                                f_var_lanes[ll],
                                f_norm_lanes[ll],
                                &trial_p,
                                interp_def,
                            );
                            const improved = if (self.corr_crit == .ssd)
                                (std.math.isFinite(tc) and tc <= prev_cost[ll])
                            else
                                (std.math.isFinite(tc) and tc >= prev_cost[ll]);
                            if (improved) {
                                best_p = trial_p;
                                best_cost = tc;
                                break;
                            }
                        }
                        inline for (0..N) |kk| {
                            p_lanes[kk][ll] = best_p[kk];
                        }
                        cost_lanes[ll] = best_cost;
                        final_cost[ll] = best_cost;
                        prev_cost[ll] = best_cost;
                        if (bt == 8) {
                            conv_arr[ll] = true;
                            active_arr[ll] = false;
                        }
                        continue;
                    }
                }

                iters[ll] = @intCast(iter + 1);
                final_cost[ll] = cost_lanes[ll];
                if (self.corr_crit != .ssd and g_norm_lanes[ll] <= 1e-15) {
                    active_arr[ll] = false;
                    continue;
                }

                var rhs = lagomath.Vec(N, f64).initZeros();
                inline for (0..N) |kk| {
                    rhs.set(kk, -grad_lanes[kk][ll]);
                }
                const dp_vec = switch (factors[ll]) {
                    .chol => |cf| lagomath.linsolve.solveCholeskyFactoredStack(
                        N,
                        f64,
                        cf,
                        rhs,
                    ) catch lagomath.Vec(N, f64).initZeros(),
                    .lu => |lf| lagomath.linsolve.solveLUFactoredStack(
                        N,
                        f64,
                        lf,
                        rhs,
                    ) catch lagomath.Vec(N, f64).initZeros(),
                    .invalid => lagomath.Vec(N, f64).initZeros(),
                };

                var dp_arr: [N]f64 = undefined;
                var dp_sq: f64 = 0.0;
                inline for (0..N) |kk| {
                    const dv = dp_vec.get(kk);
                    dp_arr[kk] = dv;
                    dp_sq += dv * dv;
                }
                const dp_norm = @sqrt(dp_sq);
                last_xtol[ll] = dp_norm;
                prev_cost[ll] = cost_lanes[ll];
                has_prev[ll] = true;

                if (!std.math.isFinite(dp_norm)) {
                    active_arr[ll] = false;
                    continue;
                }

                var cur_p: [N]f64 = undefined;
                var next_p: [N]f64 = undefined;
                inline for (0..N) |kk| {
                    cur_p[kk] = p_lanes[kk][ll];
                }
                prev_p[ll] = cur_p;
                prev_dp[ll] = dp_arr;
                shapefunc.composeInverse(SHAPE, &cur_p, &dp_arr, &next_p);
                inline for (0..N) |kk| {
                    p_lanes[kk][ll] = next_p[kk];
                }
            }

            inline for (0..N) |kk| {
                p_vec[kk] = p_lanes[kk];
            }
        }

        var out: [W]optimizer_mod.OptResult = undefined;
        var p_final: [N][W]f64 = undefined;
        inline for (0..N) |kk| {
            p_final[kk] = p_vec[kk];
        }
        for (0..W) |ll| {
            var res = optimizer_mod.OptResult{};
            res.iter = iters[ll];
            res.u = p_final[0][ll];
            res.v = p_final[1][ll];
            res.cost = final_cost[ll];
            res.ftol = last_ftol[ll];
            res.xtol = last_xtol[ll];
            res.converged = conv_arr[ll];
            res.valid_match = conv_arr[ll] and
                (self.corr_crit == .ssd or final_cost[ll] >= self.threshold);
            inline for (0..N) |kk| {
                res.p[kk] = p_final[kk][ll];
            }
            out[ll] = res;
        }
        return out;
    }
};

fn rgSimdWorker(
    allocator: std.mem.Allocator,
    io: std.Io,
    interp_ref: *const interp_mod.Interpolator,
    interp_def: *const interp_mod.Interpolator,
    ss_grid: *const subset_mod.SubsetGrid,
    conf: config.Config,
    fft_u: ?[]const f64,
    fft_v: ?[]const f64,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
    computed_mask: []std.atomic.Value(u8),
    queue: *rg_mod.QueueGlobal,
) void {
    const size_x: usize = @intCast(ss_grid.size_x);
    const size_y: usize = @intCast(ss_grid.size_y);
    const num_params = config.numShapeParams(conf.shape_func);

    var opt_simd = OptimizerSimdW.init(
        allocator,
        conf.shape_func,
        conf.corr_crit,
        conf.max_iter,
        conf.precision,
        conf.threshold,
        size_x,
        size_y,
    ) catch return;
    defer opt_simd.deinit(allocator);

    const img_w: f64 = @floatFromInt(interp_def.pxHori());
    const img_h: f64 = @floatFromInt(interp_def.pxVert());
    const half_x: f64 = @floatFromInt(@divTrunc(ss_grid.size_x, 2));
    const half_y: f64 = @floatFromInt(@divTrunc(ss_grid.size_y, 2));

    var popped: [W]rg_mod.RgPoint = undefined;
    var push_buf: [4 * W]rg_mod.RgPoint = undefined;

    var batch_idx: [W]usize = undefined;
    var cx_arr: [W]f64 = undefined;
    var cy_arr: [W]f64 = undefined;
    var init_p: [W][optimizer_mod.MAX_PARAMS]f64 = undefined;

    while (true) {
        const pop_count = queue.popBatch(io, &popped);
        if (pop_count == 0) {
            break;
        }

        var push_count: usize = 0;
        var batch_count: usize = 0;

        for (0..pop_count) |pi| {
            const current = popped[pi];
            for (ss_grid.neighborsOf(current.idx)) |nidx_i| {
                const nidx: usize = @intCast(nidx_i);
                if (computed_mask[nidx].swap(1, .acq_rel) != 0) {
                    continue;
                }

                if (!ss_grid.active_ss[nidx]) {
                    results_def.setSubset(.{}, nidx);
                    continue;
                }

                const cx = ss_grid.coords[2 * nidx];
                const cy = ss_grid.coords[2 * nidx + 1];

                var p_seed: [optimizer_mod.MAX_PARAMS]f64 = @splat(0.0);
                var has_seed = false;
                if (results_def.valid_match[current.idx]) {
                    var best_nb = current.idx;
                    var best_cost = results_def.cost[current.idx];
                    for (ss_grid.neighborsOf(nidx)) |cand_i| {
                        const cand: usize = @intCast(cand_i);
                        if (results_def.valid_match[cand] and
                            results_def.cost[cand] > best_cost)
                        {
                            best_cost = results_def.cost[cand];
                            best_nb = cand;
                        }
                    }
                    const nb_off = best_nb * num_params;
                    for (0..num_params) |kk| {
                        p_seed[kk] = results_def.p[nb_off + kk];
                    }
                    p_seed[0] = results_def.u[best_nb] - results_ref.u[best_nb];
                    p_seed[1] = results_def.v[best_nb] - results_ref.v[best_nb];
                    has_seed = true;
                } else if (fft_u != null and fft_v != null) {
                    p_seed[0] = fft_u.?[nidx];
                    p_seed[1] = fft_v.?[nidx];
                    has_seed = true;
                }

                if (!has_seed or isOutOfFrame(
                    conf.out_of_frame,
                    cx,
                    cy,
                    p_seed[0],
                    p_seed[1],
                    half_x,
                    half_y,
                    img_w,
                    img_h,
                )) {
                    results_def.setSubset(.{}, nidx);
                    push_buf[push_count] = .{ .idx = nidx, .val = 0.0 };
                    push_count += 1;
                    continue;
                }

                batch_idx[batch_count] = nidx;
                cx_arr[batch_count] = cx;
                cy_arr[batch_count] = cy;
                init_p[batch_count] = p_seed;
                batch_count += 1;

                if (batch_count == W) {
                    const batch_res = opt_simd.solveBatchWithParams(
                        cx_arr,
                        cy_arr,
                        init_p,
                        interp_ref,
                        interp_def,
                    );
                    for (0..W) |ll| {
                        var r = batch_res[ll];
                        const s_id = batch_idx[ll];
                        r.u += results_ref.u[s_id];
                        r.v += results_ref.v[s_id];
                        results_def.setSubset(r, s_id);
                        push_buf[push_count] = .{ .idx = s_id, .val = r.cost };
                        push_count += 1;
                    }
                    batch_count = 0;
                }
            }
        }

        if (batch_count > 0) {
            for (batch_count..W) |ll| {
                cx_arr[ll] = cx_arr[0];
                cy_arr[ll] = cy_arr[0];
                init_p[ll] = init_p[0];
            }
            const batch_res = opt_simd.solveBatchWithParams(
                cx_arr,
                cy_arr,
                init_p,
                interp_ref,
                interp_def,
            );
            for (0..batch_count) |ll| {
                var r = batch_res[ll];
                const s_id = batch_idx[ll];
                r.u += results_ref.u[s_id];
                r.v += results_ref.v[s_id];
                results_def.setSubset(r, s_id);
                push_buf[push_count] = .{ .idx = s_id, .val = r.cost };
                push_count += 1;
            }
        }

        queue.pushSlice(io, push_buf[0..push_count]) catch return;
    }
}

pub fn runMultiwindowRgSimd(
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator,
    interp_def: *const interp_mod.Interpolator,
    pyramid: *multiwindow_mod.MultiwindowPyramid,
    conf: config.Config,
    snapped_seeds: []const config.SeedPoint,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
) !void {
    try pyramid.calcRigidDisplacements(
        allocator,
        exec,
        interp_ref,
        interp_def,
        conf.fft_precision,
    );

    const finest = pyramid.back();
    const ss_grid = &finest.grid;
    const num_ss = ss_grid.num;
    if (num_ss == 0) {
        return;
    }

    const computed_mask = try allocator.alloc(std.atomic.Value(u8), num_ss);
    defer allocator.free(computed_mask);
    for (computed_mask) |*flag| {
        flag.* = std.atomic.Value(u8).init(0);
    }

    const workers = exec.workers_num;
    var queue = rg_mod.QueueGlobal.init(allocator, workers);
    defer queue.deinit();

    // Seed initialization (scalar, identical to reliability).
    {
        const size_x: usize = @intCast(ss_grid.size_x);
        const size_y: usize = @intCast(ss_grid.size_y);
        var ss_ref = try subset_mod.Subset(f64, true).init(allocator, size_x, size_y);
        defer ss_ref.deinit(allocator);
        var ss_def = try subset_mod.Subset(f64, true).init(allocator, size_x, size_y);
        defer ss_def.deinit(allocator);
        var opt = try optimizer_mod.Optimizer.init(
            allocator,
            conf.optimizer,
            conf.shape_func,
            conf.corr_crit,
            conf.max_iter,
            conf.precision,
            conf.threshold,
            size_x * size_y,
        );
        defer opt.deinit(allocator);

        for (snapped_seeds) |seed| {
            const grid_x: usize = @intCast(@divTrunc(seed.x, ss_grid.step));
            const grid_y: usize = @intCast(@divTrunc(seed.y, ss_grid.step));
            const idx_i = ss_grid.mask[grid_y * ss_grid.num_ss_x + grid_x];
            if (idx_i < 0) {
                return scans.ScanError.SeedInactive;
            }
            const idx: usize = @intCast(idx_i);
            if (!ss_grid.active_ss[idx]) {
                return scans.ScanError.SeedInactive;
            }

            computed_mask[idx].store(1, .release);
            const cx = ss_grid.coords[2 * idx];
            const cy = ss_grid.coords[2 * idx + 1];
            ss_ref.fillFromCentreCoords(cx, cy, interp_ref);
            ss_ref.shiftToLocalCoordinates(cx, cy);
            opt.copyParamsFromFft(idx, finest.u, finest.v);

            var seed_res = opt.solve(cx, cy, &ss_ref, &ss_def, interp_ref, interp_def, true);
            if (!seed_res.valid_match) {
                return scans.ScanError.SeedFailedConvergence;
            }
            seed_res.u += results_ref.u[idx];
            seed_res.v += results_ref.v[idx];
            results_def.setSubset(seed_res, idx);
            try queue.pushOne(exec.io, .{ .idx = idx, .val = seed_res.cost });
        }
    }

    const WorkerCtx = struct {
        allocator: std.mem.Allocator,
        io: std.Io,
        interp_ref: *const interp_mod.Interpolator,
        interp_def: *const interp_mod.Interpolator,
        ss_grid: *const subset_mod.SubsetGrid,
        conf: config.Config,
        fft_u: []const f64,
        fft_v: []const f64,
        results_ref: *const results_mod.ResultArrays,
        results_def: *results_mod.ResultArrays,
        computed_mask: []std.atomic.Value(u8),
        queue: *rg_mod.QueueGlobal,

        fn run(ctx_ptr: *anyopaque, _: usize, _: usize, _: usize) void {
            const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
            rgSimdWorker(
                ctx.allocator,
                ctx.io,
                ctx.interp_ref,
                ctx.interp_def,
                ctx.ss_grid,
                ctx.conf,
                ctx.fft_u,
                ctx.fft_v,
                ctx.results_ref,
                ctx.results_def,
                ctx.computed_mask,
                ctx.queue,
            );
        }
    };

    var ctx = WorkerCtx{
        .allocator = allocator,
        .io = exec.io,
        .interp_ref = interp_ref,
        .interp_def = interp_def,
        .ss_grid = ss_grid,
        .conf = conf,
        .fft_u = finest.u,
        .fft_v = finest.v,
        .results_ref = results_ref,
        .results_def = results_def,
        .computed_mask = computed_mask,
        .queue = &queue,
    };
    try exec.runStaticRange(&ctx, WorkerCtx.run, workers);
}

pub fn runSinglewindowRgStereoSimd(
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator,
    interp_def: *const interp_mod.Interpolator,
    ss_grid: *const subset_mod.SubsetGrid,
    conf: config.Config,
    snapped_seeds: []const config.SeedPoint,
    results_ref: *const results_mod.ResultArrays,
    stereo_info: scans.StereoSeedInfo,
    results_def: *results_mod.ResultArrays,
) !void {
    results_def.reset();
    const num_ss = ss_grid.num;
    if (num_ss == 0) {
        return;
    }

    const computed_mask = try allocator.alloc(std.atomic.Value(u8), num_ss);
    defer allocator.free(computed_mask);
    for (computed_mask) |*flag| {
        flag.* = std.atomic.Value(u8).init(0);
    }

    const workers = exec.workers_num;
    var queue = rg_mod.QueueGlobal.init(allocator, workers);
    defer queue.deinit();

    {
        const size_x: usize = @intCast(ss_grid.size_x);
        const size_y: usize = @intCast(ss_grid.size_y);
        var ss_ref = try subset_mod.Subset(f64, true).init(allocator, size_x, size_y);
        defer ss_ref.deinit(allocator);
        var ss_def = try subset_mod.Subset(f64, true).init(allocator, size_x, size_y);
        defer ss_def.deinit(allocator);
        var opt = try optimizer_mod.Optimizer.init(
            allocator,
            conf.optimizer,
            conf.shape_func,
            conf.corr_crit,
            conf.max_iter,
            conf.precision,
            conf.threshold,
            size_x * size_y,
        );
        defer opt.deinit(allocator);

        for (snapped_seeds) |seed| {
            const grid_x: usize = @intCast(@divTrunc(seed.x, ss_grid.step));
            const grid_y: usize = @intCast(@divTrunc(seed.y, ss_grid.step));
            const idx_i = ss_grid.mask[grid_y * ss_grid.num_ss_x + grid_x];
            if (idx_i < 0) {
                return scans.ScanError.SeedInactive;
            }
            const idx: usize = @intCast(idx_i);
            if (!ss_grid.active_ss[idx]) {
                return scans.ScanError.SeedInactive;
            }

            computed_mask[idx].store(1, .release);
            const cx = ss_grid.coords[2 * idx];
            const cy = ss_grid.coords[2 * idx + 1];
            ss_ref.fillFromCentreCoords(cx, cy, interp_ref);
            ss_ref.shiftToLocalCoordinates(cx, cy);

            const offset_x = if (stereo_info.temporal_u) |tu| tu[idx] else 0.0;
            const offset_y = if (stereo_info.temporal_v) |tv| tv[idx] else 0.0;
            const epi_x: usize = @intCast(2 * conf.epi_search_distance);
            const epi_y: usize = @intCast(
                2 * conf.epi_distance_threshold + ss_grid.size_y,
            );
            try stereo_mod.getRigidTranslationFromRectifiedFft(
                allocator,
                cx,
                cy,
                size_x,
                size_y,
                epi_x,
                epi_y,
                stereo_info.fundamental,
                interp_ref,
                interp_def,
                offset_x,
                offset_y,
                opt.params[0..opt.num_params],
            );

            var seed_res = opt.solve(
                cx,
                cy,
                &ss_ref,
                &ss_def,
                interp_ref,
                interp_def,
                true,
            );
            if (!seed_res.valid_match) {
                return scans.ScanError.SeedFailedConvergence;
            }
            seed_res.u += results_ref.u[idx];
            seed_res.v += results_ref.v[idx];
            results_def.setSubset(seed_res, idx);
            try queue.pushOne(exec.io, .{ .idx = idx, .val = seed_res.cost });
        }
    }

    const WorkerCtx = struct {
        allocator: std.mem.Allocator,
        io: std.Io,
        interp_ref: *const interp_mod.Interpolator,
        interp_def: *const interp_mod.Interpolator,
        ss_grid: *const subset_mod.SubsetGrid,
        conf: config.Config,
        results_ref: *const results_mod.ResultArrays,
        results_def: *results_mod.ResultArrays,
        computed_mask: []std.atomic.Value(u8),
        queue: *rg_mod.QueueGlobal,

        fn run(ctx_ptr: *anyopaque, _: usize, _: usize, _: usize) void {
            const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
            rgSimdWorker(
                ctx.allocator,
                ctx.io,
                ctx.interp_ref,
                ctx.interp_def,
                ctx.ss_grid,
                ctx.conf,
                null,
                null,
                ctx.results_ref,
                ctx.results_def,
                ctx.computed_mask,
                ctx.queue,
            );
        }
    };

    var ctx = WorkerCtx{
        .allocator = allocator,
        .io = exec.io,
        .interp_ref = interp_ref,
        .interp_def = interp_def,
        .ss_grid = ss_grid,
        .conf = conf,
        .results_ref = results_ref,
        .results_def = results_def,
        .computed_mask = computed_mask,
        .queue = &queue,
    };
    try exec.runStaticRange(&ctx, WorkerCtx.run, workers);
}

pub fn runWarmStartRgSimd(
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator,
    interp_def: *const interp_mod.Interpolator,
    ss_grid: *const subset_mod.SubsetGrid,
    conf: config.Config,
    snapped_seeds: []const config.SeedPoint,
    results_ref: *const results_mod.ResultArrays,
    prev_r: *const results_mod.ResultArrays,
    warm_u: []const f64,
    warm_v: []const f64,
    results_def: *results_mod.ResultArrays,
) !void {
    results_def.reset();
    const num_ss = ss_grid.num;
    if (num_ss == 0) {
        return;
    }

    const computed_mask = try allocator.alloc(std.atomic.Value(u8), num_ss);
    defer allocator.free(computed_mask);
    for (computed_mask) |*flag| {
        flag.* = std.atomic.Value(u8).init(0);
    }

    const workers = exec.workers_num;
    var queue = rg_mod.QueueGlobal.init(allocator, workers);
    defer queue.deinit();

    {
        const size_x: usize = @intCast(ss_grid.size_x);
        const size_y: usize = @intCast(ss_grid.size_y);
        var ss_ref = try subset_mod.Subset(f64, true).init(allocator, size_x, size_y);
        defer ss_ref.deinit(allocator);
        var ss_def = try subset_mod.Subset(f64, true).init(allocator, size_x, size_y);
        defer ss_def.deinit(allocator);
        var opt = try optimizer_mod.Optimizer.init(
            allocator,
            conf.optimizer,
            conf.shape_func,
            conf.corr_crit,
            conf.max_iter,
            conf.precision,
            conf.threshold,
            size_x * size_y,
        );
        defer opt.deinit(allocator);

        for (snapped_seeds) |seed| {
            const grid_x: usize = @intCast(@divTrunc(seed.x, ss_grid.step));
            const grid_y: usize = @intCast(@divTrunc(seed.y, ss_grid.step));
            const idx_i = ss_grid.mask[grid_y * ss_grid.num_ss_x + grid_x];
            if (idx_i < 0) {
                return scans.ScanError.SeedInactive;
            }
            const idx: usize = @intCast(idx_i);
            if (!ss_grid.active_ss[idx]) {
                return scans.ScanError.SeedInactive;
            }

            computed_mask[idx].store(1, .release);
            const cx = ss_grid.coords[2 * idx];
            const cy = ss_grid.coords[2 * idx + 1];
            ss_ref.fillFromCentreCoords(cx, cy, interp_ref);
            ss_ref.shiftToLocalCoordinates(cx, cy);

            const np = opt.num_params;
            if (prev_r.valid_match[idx]) {
                const p_off = idx * prev_r.num_params;
                for (0..np) |pp| {
                    opt.params[pp] = prev_r.p[p_off + pp];
                }
                opt.params[0] = warm_u[idx];
                opt.params[1] = warm_v[idx];
            } else {
                opt.setRigidDisplacement(warm_u[idx], warm_v[idx]);
            }

            var seed_res = opt.solve(
                cx,
                cy,
                &ss_ref,
                &ss_def,
                interp_ref,
                interp_def,
                true,
            );
            if (!seed_res.valid_match) {
                return scans.ScanError.SeedFailedConvergence;
            }
            seed_res.u += results_ref.u[idx];
            seed_res.v += results_ref.v[idx];
            results_def.setSubset(seed_res, idx);
            try queue.pushOne(exec.io, .{ .idx = idx, .val = seed_res.cost });
        }
    }

    const WorkerCtx = struct {
        allocator: std.mem.Allocator,
        io: std.Io,
        interp_ref: *const interp_mod.Interpolator,
        interp_def: *const interp_mod.Interpolator,
        ss_grid: *const subset_mod.SubsetGrid,
        conf: config.Config,
        fft_u: []const f64,
        fft_v: []const f64,
        results_ref: *const results_mod.ResultArrays,
        results_def: *results_mod.ResultArrays,
        computed_mask: []std.atomic.Value(u8),
        queue: *rg_mod.QueueGlobal,

        fn run(ctx_ptr: *anyopaque, _: usize, _: usize, _: usize) void {
            const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
            rgSimdWorker(
                ctx.allocator,
                ctx.io,
                ctx.interp_ref,
                ctx.interp_def,
                ctx.ss_grid,
                ctx.conf,
                ctx.fft_u,
                ctx.fft_v,
                ctx.results_ref,
                ctx.results_def,
                ctx.computed_mask,
                ctx.queue,
            );
        }
    };

    var ctx = WorkerCtx{
        .allocator = allocator,
        .io = exec.io,
        .interp_ref = interp_ref,
        .interp_def = interp_def,
        .ss_grid = ss_grid,
        .conf = conf,
        .fft_u = warm_u,
        .fft_v = warm_v,
        .results_ref = results_ref,
        .results_def = results_def,
        .computed_mask = computed_mask,
        .queue = &queue,
    };
    try exec.runStaticRange(&ctx, WorkerCtx.run, workers);
}

pub fn runMultiwindowRastRelSimd(
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator,
    interp_def: *const interp_mod.Interpolator,
    pyramid: *multiwindow_mod.MultiwindowPyramid,
    conf: config.Config,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
) !void {
    try pyramid.calcRigidDisplacements(
        allocator,
        exec,
        interp_ref,
        interp_def,
        conf.fft_precision,
    );
    try runFinestRastRelSimd(
        allocator,
        exec,
        interp_ref,
        interp_def,
        pyramid.back(),
        conf,
        results_ref,
        results_def,
    );
}

pub fn runFinestRastRelSimd(
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator,
    interp_def: *const interp_mod.Interpolator,
    finest: *const multiwindow_mod.WindowLevel,
    conf: config.Config,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
) !void {
    // Pass 0: fast 15-iteration S-wide SIMD raster pass.
    try scans.runFinestRasterSimd(
        allocator,
        exec,
        interp_ref,
        interp_def,
        finest,
        conf,
        results_ref,
        results_def,
    );

    const ss_grid = &finest.grid;
    const num_ss = ss_grid.num;
    if (num_ss == 0) {
        return;
    }

    const computed_mask = try allocator.alloc(std.atomic.Value(u8), num_ss);
    defer allocator.free(computed_mask);

    const workers = exec.workers_num;
    var queue = rg_mod.QueueGlobal.init(allocator, workers);
    defer queue.deinit();

    // Mark Pass-0 converged subsets as done and seed QueueGlobal with
    // converged frontier subsets that border at least one failed active subset.
    var frontier_count: usize = 0;
    for (0..num_ss) |ss| {
        if (results_def.valid_match[ss]) {
            computed_mask[ss] = std.atomic.Value(u8).init(1);
            var has_unsolved_nb = false;
            for (ss_grid.neighborsOf(ss)) |nidx_i| {
                const nidx: usize = @intCast(nidx_i);
                if (ss_grid.active_ss[nidx] and !results_def.valid_match[nidx]) {
                    has_unsolved_nb = true;
                    break;
                }
            }
            if (has_unsolved_nb) {
                try queue.pushOne(exec.io, .{ .idx = ss, .val = results_def.cost[ss] });
                frontier_count += 1;
            }
        } else {
            computed_mask[ss] = std.atomic.Value(u8).init(0);
        }
    }

    if (frontier_count == 0) {
        return;
    }

    const WorkerCtx = struct {
        allocator: std.mem.Allocator,
        io: std.Io,
        interp_ref: *const interp_mod.Interpolator,
        interp_def: *const interp_mod.Interpolator,
        ss_grid: *const subset_mod.SubsetGrid,
        conf: config.Config,
        fft_u: []const f64,
        fft_v: []const f64,
        results_ref: *const results_mod.ResultArrays,
        results_def: *results_mod.ResultArrays,
        computed_mask: []std.atomic.Value(u8),
        queue: *rg_mod.QueueGlobal,

        fn run(ctx_ptr: *anyopaque, _: usize, _: usize, _: usize) void {
            const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
            rgSimdWorker(
                ctx.allocator,
                ctx.io,
                ctx.interp_ref,
                ctx.interp_def,
                ctx.ss_grid,
                ctx.conf,
                ctx.fft_u,
                ctx.fft_v,
                ctx.results_ref,
                ctx.results_def,
                ctx.computed_mask,
                ctx.queue,
            );
        }
    };

    var ctx = WorkerCtx{
        .allocator = allocator,
        .io = exec.io,
        .interp_ref = interp_ref,
        .interp_def = interp_def,
        .ss_grid = ss_grid,
        .conf = conf,
        .fft_u = finest.u,
        .fft_v = finest.v,
        .results_ref = results_ref,
        .results_def = results_def,
        .computed_mask = computed_mask,
        .queue = &queue,
    };
    try exec.runStaticRange(&ctx, WorkerCtx.run, workers);
}
