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
const interp_simd = @import("interp_simd.zig");
const optimizer_mod = @import("optimizer.zig");
const shapefunc = @import("shapefunc.zig");

const F = buildconfig.F;
const S = buildconfig.S;
const VecSF = buildconfig.VecSF;
const VecSB = buildconfig.VecSB;

pub const OptimizerSimd = struct {
    shape_func: config.ShapeFunc,
    corr_crit: config.CorrCrit,
    max_iter: i32,
    precision: f64,
    threshold: f64,
    size_x: usize,
    size_y: usize,
    num_px: usize,
    num_params: usize,
    local_x: []f64,
    local_y: []f64,
    f_vals: []VecSF,
    f_dx: []VecSF,
    f_dy: []VecSF,
    g_vals: []VecSF,
    sd: []VecSF,

    pub fn init(
        allocator: std.mem.Allocator,
        shape_func: config.ShapeFunc,
        corr_crit: config.CorrCrit,
        max_iter: i32,
        precision: f64,
        threshold: f64,
        size_x: usize,
        size_y: usize,
    ) !OptimizerSimd {
        const num_px = size_x * size_y;
        const num_params = config.numShapeParams(shape_func);

        const local_x = try allocator.alloc(f64, num_px);
        errdefer allocator.free(local_x);
        const local_y = try allocator.alloc(f64, num_px);
        errdefer allocator.free(local_y);
        const f_vals = try allocator.alloc(VecSF, num_px);
        errdefer allocator.free(f_vals);
        const f_dx = try allocator.alloc(VecSF, num_px);
        errdefer allocator.free(f_dx);
        const f_dy = try allocator.alloc(VecSF, num_px);
        errdefer allocator.free(f_dy);
        const g_vals = try allocator.alloc(VecSF, num_px);
        errdefer allocator.free(g_vals);
        const sd = try allocator.alloc(VecSF, num_params * num_px);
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
            .size_x = size_x,
            .size_y = size_y,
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

    pub fn deinit(self: *OptimizerSimd, allocator: std.mem.Allocator) void {
        allocator.free(self.local_x);
        allocator.free(self.local_y);
        allocator.free(self.f_vals);
        allocator.free(self.f_dx);
        allocator.free(self.f_dy);
        allocator.free(self.g_vals);
        allocator.free(self.sd);
    }

    pub fn solveBatch(
        self: *OptimizerSimd,
        cx_arr: [S]f64,
        cy_arr: [S]f64,
        u0_arr: [S]f64,
        v0_arr: [S]f64,
        interp_ref: *const interp_mod.Interpolator,
        interp_def: *const interp_mod.Interpolator,
    ) [S]optimizer_mod.OptResult {
        var init_p: [S][optimizer_mod.MAX_PARAMS]f64 = @splat(@splat(0.0));
        for (0..S) |ll| {
            init_p[ll][0] = u0_arr[ll];
            init_p[ll][1] = v0_arr[ll];
        }
        return self.solveBatchWithParams(
            cx_arr,
            cy_arr,
            init_p,
            interp_ref,
            interp_def,
        );
    }

    pub fn solveBatchWithParams(
        self: *OptimizerSimd,
        cx_arr: [S]f64,
        cy_arr: [S]f64,
        init_p: [S][optimizer_mod.MAX_PARAMS]f64,
        interp_ref: *const interp_mod.Interpolator,
        interp_def: *const interp_mod.Interpolator,
    ) [S]optimizer_mod.OptResult {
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
        self: *const OptimizerSimd,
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
            const lx = self.local_x[pp];
            const ly = self.local_y[pp];
            const wp = warpScalar(SHAPE, lx, ly, p_arr);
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
            const lx = self.local_x[pp];
            const ly = self.local_y[pp];
            const wp = warpScalar(SHAPE, lx, ly, p_arr);
            const g_val = interp_def.eval(cx + wp[0], cy + wp[1]);
            const f_lanes: [S]f64 = self.f_vals[pp];
            const r = (f_lanes[ll] - f_mean_l) - ratio * (g_val - g_mean);
            ssd += r * r;
        }
        return switch (self.corr_crit) {
            .znssd, .nssd => 1.0 - 0.5 * (ssd / @max(f_var_l, 1e-15)),
            .ssd => ssd,
        };
    }

    fn solveBatchShape(
        self: *OptimizerSimd,
        comptime SHAPE: config.ShapeFunc,
        cx_arr: [S]f64,
        cy_arr: [S]f64,
        init_p: [S][optimizer_mod.MAX_PARAMS]f64,
        interp_ref: *const interp_mod.Interpolator,
        interp_def: *const interp_mod.Interpolator,
    ) [S]optimizer_mod.OptResult {
        @setEvalBranchQuota(4000);
        const N = comptime config.numShapeParams(SHAPE);
        const num_px = self.num_px;
        const n_f: VecSF = @splat(@as(F, @floatFromInt(num_px)));
        const zero: VecSF = @splat(0.0);
        const eps: VecSF = @splat(1e-15);

        var cx_f: [S]F = undefined;
        var cy_f: [S]F = undefined;
        inline for (0..S) |ll| {
            cx_f[ll] = @floatCast(cx_arr[ll]);
            cy_f[ll] = @floatCast(cy_arr[ll]);
        }
        const cx_v: VecSF = cx_f;
        const cy_v: VecSF = cy_f;

        // 1. Sample reference subset values and gradients in 8-wide SIMD.
        var f_sum: VecSF = zero;
        var f_sq_sum: VecSF = zero;
        for (0..num_px) |pp| {
            const lx_v: VecSF = @splat(@as(F, @floatCast(self.local_x[pp])));
            const ly_v: VecSF = @splat(@as(F, @floatCast(self.local_y[pp])));
            const sample = interp_simd.evalAndDerivsVec(
                interp_ref,
                cx_v + lx_v,
                cy_v + ly_v,
            );
            self.f_vals[pp] = sample.val;
            self.f_dx[pp] = sample.dx;
            self.f_dy[pp] = sample.dy;
            f_sum += sample.val;
            f_sq_sum = @mulAdd(VecSF, sample.val, sample.val, f_sq_sum);
        }

        const f_mean: VecSF = switch (self.corr_crit) {
            .znssd => f_sum / n_f,
            .nssd, .ssd => zero,
        };
        const f_var: VecSF = switch (self.corr_crit) {
            .znssd => @max(f_sq_sum - f_sum * f_mean, zero),
            .nssd => @max(f_sq_sum, zero),
            .ssd => @splat(1.0),
        };
        const f_norm: VecSF = switch (self.corr_crit) {
            .znssd, .nssd => @sqrt(f_var),
            .ssd => @splat(1.0),
        };
        const valid_ref_mask: VecSB = (f_sum != zero) & (f_norm > eps);

        // 2. Compute steepest descent and N x N symmetric Hessian in 8-wide SIMD.
        var hess: [N][N]VecSF = undefined;
        inline for (0..N) |rr| {
            inline for (0..N) |cc| {
                hess[rr][cc] = zero;
            }
        }

        for (0..num_px) |pp| {
            const dx_v = self.f_dx[pp];
            const dy_v = self.f_dy[pp];
            const lx_v: VecSF = @splat(@as(F, @floatCast(self.local_x[pp])));
            const ly_v: VecSF = @splat(@as(F, @floatCast(self.local_y[pp])));

            var sd_px: [N]VecSF = undefined;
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
                    hess[rr][cc] = @mulAdd(VecSF, sd_px[rr], sd_px[cc], hess[rr][cc]);
                }
            }
        }

        // 3. Factor each lane's N x N Hessian once per batch.
        const FactoredHess = union(enum) {
            chol: lagomath.linsolve.CholeskyStack(N, f64),
            lu: lagomath.linsolve.LUStack(N, f64),
            invalid,
        };
        var factors: [S]FactoredHess = @splat(.invalid);

        var active_arr: [S]bool = valid_ref_mask;
        for (0..S) |ll| {
            if (!active_arr[ll]) continue;
            var h_mat = lagomath.Mat(N, N, f64).initZeros();
            inline for (0..N) |rr| {
                inline for (rr..N) |cc| {
                    const h_lanes: [S]F = hess[rr][cc];
                    h_mat.mat[rr][cc] = @floatCast(h_lanes[ll]);
                    h_mat.mat[cc][rr] = @floatCast(h_lanes[ll]);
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

        // 4. Initialize parameters p[N] in VecSF.
        var p_vec: [N]VecSF = @splat(zero);
        inline for (0..N) |kk| {
            var lane_vals: [S]F = undefined;
            inline for (0..S) |ll| {
                lane_vals[ll] = @floatCast(init_p[ll][kk]);
            }
            p_vec[kk] = lane_vals;
        }

        const f_mean_lanes: [S]F = f_mean;
        const f_var_lanes: [S]F = f_var;
        const f_norm_lanes: [S]F = f_norm;

        var iters: [S]i32 = @splat(0);
        var conv_arr: [S]bool = @splat(false);
        var final_cost: [S]f64 = @splat(0.0);
        var last_xtol: [S]f64 = @splat(0.0);
        var last_ftol: [S]f64 = @splat(0.0);
        var prev_cost: [S]f64 = @splat(0.0);
        var has_prev: [S]bool = @splat(false);
        var prev_p: [S][N]f64 = undefined;
        var prev_dp: [S][N]f64 = undefined;

        const max_iter: usize = @intCast(self.max_iter);
        for (0..max_iter) |iter| {
            var any_active = false;
            inline for (0..S) |ll| {
                if (active_arr[ll]) any_active = true;
            }
            if (!any_active) break;

            // Warp and interpolate deformed intensities in 8-wide SIMD.
            var g_sum: VecSF = zero;
            var g_sq_sum: VecSF = zero;
            for (0..num_px) |pp| {
                const lx_v: VecSF = @splat(@as(F, @floatCast(self.local_x[pp])));
                const ly_v: VecSF = @splat(@as(F, @floatCast(self.local_y[pp])));

                var wx: VecSF = undefined;
                var wy: VecSF = undefined;
                if (comptime SHAPE == .rigid) {
                    wx = cx_v + lx_v + p_vec[0];
                    wy = cy_v + ly_v + p_vec[1];
                } else if (comptime SHAPE == .affine) {
                    wx = cx_v + lx_v + p_vec[0] +
                        p_vec[2] * lx_v + p_vec[3] * ly_v;
                    wy = cy_v + ly_v + p_vec[1] +
                        p_vec[4] * lx_v + p_vec[5] * ly_v;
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

                const g_v = interp_simd.evalVec(interp_def, wx, wy);
                self.g_vals[pp] = g_v;
                g_sum += g_v;
                g_sq_sum = @mulAdd(VecSF, g_v, g_v, g_sq_sum);
            }

            const g_mean: VecSF = switch (self.corr_crit) {
                .znssd => g_sum / n_f,
                .nssd, .ssd => zero,
            };
            const g_var: VecSF = switch (self.corr_crit) {
                .znssd => @max(g_sq_sum - g_sum * g_mean, zero),
                .nssd => @max(g_sq_sum, zero),
                .ssd => @splat(1.0),
            };
            const g_norm: VecSF = switch (self.corr_crit) {
                .znssd, .nssd => @sqrt(g_var),
                .ssd => @splat(1.0),
            };
            const safe_g_norm = @select(F, g_norm > eps, g_norm, @as(VecSF, @splat(1.0)));
            const ratio: VecSF = switch (self.corr_crit) {
                .znssd, .nssd => f_norm / safe_g_norm,
                .ssd => @splat(1.0),
            };

            // Accumulate residuals, cost, and N-element gradient in 8-wide SIMD.
            var grad: [N]VecSF = @splat(zero);
            var ssd_v: VecSF = zero;
            for (0..num_px) |pp| {
                const f_c = self.f_vals[pp] - f_mean;
                const g_c = self.g_vals[pp] - g_mean;
                const resid = f_c - ratio * g_c;
                ssd_v = @mulAdd(VecSF, resid, resid, ssd_v);
                inline for (0..N) |kk| {
                    grad[kk] = @mulAdd(VecSF, self.sd[kk * num_px + pp], resid, grad[kk]);
                }
            }

            const cost_v: VecSF = switch (self.corr_crit) {
                .znssd, .nssd => @as(VecSF, @splat(1.0)) -
                    @as(VecSF, @splat(0.5)) * (ssd_v / @max(f_var, eps)),
                .ssd => ssd_v,
            };
            const cost_lanes_f: [S]F = cost_v;
            var cost_lanes: [S]f64 = undefined;
            const g_norm_lanes_f: [S]F = g_norm;
            var g_norm_lanes: [S]f64 = undefined;
            inline for (0..S) |ll| {
                cost_lanes[ll] = @floatCast(cost_lanes_f[ll]);
                g_norm_lanes[ll] = @floatCast(g_norm_lanes_f[ll]);
            }

            // Solve H * dp = -grad and compose inverse per active lane.
            var p_lanes: [N][S]f64 = undefined;
            var grad_lanes: [N][S]f64 = undefined;
            inline for (0..N) |kk| {
                const pv_f: [S]F = p_vec[kk];
                const gv_f: [S]F = grad[kk];
                inline for (0..S) |ll| {
                    p_lanes[kk][ll] = @floatCast(pv_f[ll]);
                    grad_lanes[kk][ll] = @floatCast(gv_f[ll]);
                }
            }

            for (0..S) |ll| {
                if (!active_arr[ll]) continue;

                // Check convergence first so tiny FP jitter at the minimum
                // never triggers scalar backtracking.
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
                var pv_f: [S]F = undefined;
                inline for (0..S) |ll| {
                    pv_f[ll] = @floatCast(p_lanes[kk][ll]);
                }
                p_vec[kk] = pv_f;
            }
        }

        // Assemble OptResult for each of the S lanes.
        var out: [S]optimizer_mod.OptResult = undefined;
        var p_final: [N][S]F = undefined;
        inline for (0..N) |kk| {
            p_final[kk] = p_vec[kk];
        }
        for (0..S) |ll| {
            var res = optimizer_mod.OptResult{};
            res.iter = iters[ll];
            res.u = @floatCast(p_final[0][ll]);
            res.v = @floatCast(p_final[1][ll]);
            res.cost = final_cost[ll];
            res.ftol = last_ftol[ll];
            res.xtol = last_xtol[ll];
            res.converged = conv_arr[ll];
            res.valid_match = conv_arr[ll] and
                (self.corr_crit == .ssd or final_cost[ll] >= self.threshold);
            inline for (0..N) |kk| {
                res.p[kk] = @floatCast(p_final[kk][ll]);
            }
            out[ll] = res;
        }
        return out;
    }
};
