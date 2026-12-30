// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const lagomath = @import("lagomath");
const config = @import("config.zig");
const interp_mod = @import("interp.zig");
const shapefunc = @import("shapefunc.zig");
const subset_mod = @import("subset.zig");

pub const MAX_PARAMS = shapefunc.MAX_PARAMS;

pub const OptResult = struct {
    p: [MAX_PARAMS]f64 = @splat(0.0),
    u: f64 = 0.0,
    v: f64 = 0.0,
    ftol: f64 = 0.0,
    xtol: f64 = 0.0,
    iter: i32 = 0,
    cost: f64 = 0.0,
    converged: bool = false,
    valid_match: bool = false,
};

pub fn Optimizer(comptime InterpF: type, comptime SolverF: type) type {
    return struct {
        const Self = @This();

        kind: config.OptimizerKind,
        shape_func: config.ShapeFunc,
        corr_crit: config.CorrCrit,
        num_params: usize,
        max_iter: i32,
        precision: SolverF,
        threshold: SolverF,
        num_px: usize,
        params: [MAX_PARAMS]SolverF,
        delta_p: [MAX_PARAMS]SolverF,
        trial_p: [MAX_PARAMS]SolverF,
        dfdx: []SolverF,
        dfdy: []SolverF,
        steepest_descent: []SolverF,

        pub fn init(
            allocator: std.mem.Allocator,
            kind: config.OptimizerKind,
            shape_func: config.ShapeFunc,
            corr_crit: config.CorrCrit,
            max_iter: i32,
            precision: f64,
            threshold: f64,
            num_px: usize,
        ) !Self {
            const num_params = config.numShapeParams(shape_func);
            const dfdx = try allocator.alloc(SolverF, num_px);
            errdefer allocator.free(dfdx);
            const dfdy = try allocator.alloc(SolverF, num_px);
            errdefer allocator.free(dfdy);
            const steepest_len = if (kind == .icgn) num_px * num_params else 0;
            const steepest = try allocator.alloc(SolverF, steepest_len);
            errdefer allocator.free(steepest);

            return Self{
                .kind = kind,
                .shape_func = shape_func,
                .corr_crit = corr_crit,
                .num_params = num_params,
                .max_iter = max_iter,
                .precision = @floatCast(precision),
                .threshold = @floatCast(threshold),
                .num_px = num_px,
                .params = @splat(0.0),
                .delta_p = @splat(0.0),
                .trial_p = @splat(0.0),
                .dfdx = dfdx,
                .dfdy = dfdy,
                .steepest_descent = steepest,
            };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.dfdx);
            allocator.free(self.dfdy);
            allocator.free(self.steepest_descent);
        }

        pub fn resetParams(self: *Self) void {
            @memset(&self.params, 0.0);
        }

        pub fn setRigidDisplacement(self: *Self, disp_x: f64, disp_y: f64) void {
            @memset(&self.params, 0.0);
            self.params[0] = @floatCast(disp_x);
            self.params[1] = @floatCast(disp_y);
        }

        pub fn copyParamsFromFft(
            self: *Self,
            idx: usize,
            shift_x: []const f64,
            shift_y: []const f64,
        ) void {
            self.setRigidDisplacement(shift_x[idx], shift_y[idx]);
        }

        pub fn copyParamsFromNeighSingle(
            self: *Self,
            results_p: []const f64,
            idx: usize,
        ) void {
            const base = idx * self.num_params;
            @memset(&self.params, 0.0);
            for (0..self.num_params) |kk| {
                self.params[kk] = @floatCast(results_p[base + kk]);
            }
        }

        pub fn copyParamsFromNeigh(
            self: *Self,
            results_p: []const f64,
            results_cost: []const f64,
            results_valid: []const bool,
            neigh: []const i32,
            fallback_idx: usize,
        ) void {
            @memset(&self.params, 0.0);
            var weight_sum: f64 = 0.0;
            var count: usize = 0;

            for (neigh) |nidx_i| {
                if (count == 4) {
                    break;
                }
                const nidx: usize = @intCast(nidx_i);
                if (!results_valid[nidx] or results_cost[nidx] <= 0.0) {
                    continue;
                }
                const weight = results_cost[nidx];
                const base = nidx * self.num_params;
                for (0..self.num_params) |kk| {
                    self.params[kk] += @floatCast(weight * results_p[base + kk]);
                }
                weight_sum += weight;
                count += 1;
            }

            if (weight_sum <= 0.0) {
                self.copyParamsFromNeighSingle(results_p, fallback_idx);
                return;
            }
            const inv_w: SolverF = @floatCast(1.0 / weight_sum);
            for (0..self.num_params) |kk| {
                self.params[kk] *= inv_w;
            }
        }

        pub fn averageParamsFromNeigh(
            self: *Self,
            results_p: []const f64,
            successful: []const bool,
            neigh: []const i32,
        ) usize {
            @memset(&self.params, 0.0);
            var count: usize = 0;
            for (neigh) |nidx_i| {
                const nidx: usize = @intCast(nidx_i);
                if (!successful[nidx]) {
                    continue;
                }
                const base = nidx * self.num_params;
                for (0..self.num_params) |kk| {
                    self.params[kk] += @floatCast(results_p[base + kk]);
                }
                count += 1;
            }
            if (count > 0) {
                const inv_c: SolverF = 1.0 / @as(SolverF, @floatFromInt(count));
                for (0..self.num_params) |kk| {
                    self.params[kk] *= inv_c;
                }
            }
            return count;
        }

        pub fn solve(
            self: *Self,
            cx: f64,
            cy: f64,
            ss_ref: *const subset_mod.Subset(SolverF, true),
            ss_def: *subset_mod.Subset(SolverF, true),
            interp_ref: *const interp_mod.Interpolator(InterpF),
            interp_def: *const interp_mod.Interpolator(InterpF),
            check_on_thresh: bool,
        ) OptResult {
            return switch (self.kind) {
                .icgn => switch (self.shape_func) {
                    .rigid => self.solveIcgnShape(
                        .rigid,
                        cx,
                        cy,
                        ss_ref,
                        ss_def,
                        interp_ref,
                        interp_def,
                        check_on_thresh,
                    ),
                    .affine => self.solveIcgnShape(
                        .affine,
                        cx,
                        cy,
                        ss_ref,
                        ss_def,
                        interp_ref,
                        interp_def,
                        check_on_thresh,
                    ),
                    .quad => self.solveIcgnShape(
                        .quad,
                        cx,
                        cy,
                        ss_ref,
                        ss_def,
                        interp_ref,
                        interp_def,
                        check_on_thresh,
                    ),
                },
                .falm => switch (self.shape_func) {
                    .rigid => self.solveFalmShape(
                        .rigid,
                        cx,
                        cy,
                        ss_ref,
                        ss_def,
                        interp_def,
                        check_on_thresh,
                    ),
                    .affine => self.solveFalmShape(
                        .affine,
                        cx,
                        cy,
                        ss_ref,
                        ss_def,
                        interp_def,
                        check_on_thresh,
                    ),
                    .quad => self.solveFalmShape(
                        .quad,
                        cx,
                        cy,
                        ss_ref,
                        ss_def,
                        interp_def,
                        check_on_thresh,
                    ),
                },
            };
        }

        fn computeSubsetStats(vals: []const SolverF) struct {
            mean: SolverF,
            norm: SolverF,
        } {
            const inv_n: SolverF = 1.0 / @as(SolverF, @floatFromInt(vals.len));
            var mean: SolverF = 0.0;
            for (vals) |val| {
                mean += val;
            }
            mean *= inv_n;

            var sum_sq: SolverF = 0.0;
            for (vals) |val| {
                const diff = val - mean;
                sum_sq += diff * diff;
            }
            return .{ .mean = mean, .norm = @sqrt(sum_sq) };
        }

        fn computeSubsetL2Norm(vals: []const SolverF) SolverF {
            var sum_sq: SolverF = 0.0;
            for (vals) |val| {
                sum_sq += val * val;
            }
            return @sqrt(sum_sq);
        }

        fn solveIcgnShape(
            self: *Self,
            comptime SHAPE: config.ShapeFunc,
            cx_in: f64,
            cy_in: f64,
            ss_ref: *const subset_mod.Subset(SolverF, true),
            ss_def: *subset_mod.Subset(SolverF, true),
            interp_ref: *const interp_mod.Interpolator(InterpF),
            interp_def: *const interp_mod.Interpolator(InterpF),
            check_on_thresh: bool,
        ) OptResult {
            const N = comptime config.numShapeParams(SHAPE);
            const MatNN = lagomath.Mat(N, N, SolverF);
            const VecN = lagomath.Vec(N, SolverF);
            const cx: SolverF = @floatCast(cx_in);
            const cy: SolverF = @floatCast(cy_in);

            // Reference gradients and statistics
            for (0..ss_ref.num_px) |ii| {
                const gx: InterpF = @floatCast(cx + ss_ref.x[ii]);
                const gy: InterpF = @floatCast(cy + ss_ref.y[ii]);
                self.dfdx[ii] = @floatCast(interp_ref.evalDx(gx, gy));
                self.dfdy[ii] = @floatCast(interp_ref.evalDy(gx, gy));
            }

            var mean_ref: SolverF = 0.0;
            var norm_ref: SolverF = 1.0;
            if (self.corr_crit == .znssd) {
                const st = computeSubsetStats(ss_ref.vals);
                mean_ref = st.mean;
                norm_ref = st.norm;
            } else if (self.corr_crit == .nssd) {
                norm_ref = computeSubsetL2Norm(ss_ref.vals);
            }

            var hess = MatNN.initZeros();
            const norm_eps: SolverF = if (SolverF == f32) 1e-12 else 1e-16;
            var hess_valid = norm_ref > norm_eps;
            if (hess_valid) {
                const scale: SolverF = if (self.corr_crit == .ssd) 1.0 else 1.0 / norm_ref;
                var dfdp: [N]SolverF = undefined;

                for (0..ss_ref.num_px) |ii| {
                    shapefunc.getDshapeDp(
                        SolverF,
                        SHAPE,
                        ss_ref.x[ii],
                        ss_ref.y[ii],
                        self.dfdx[ii],
                        self.dfdy[ii],
                        &dfdp,
                    );
                    const base = ii * N;
                    for (0..N) |rr| {
                        const sd_val = scale * dfdp[rr];
                        self.steepest_descent[base + rr] = sd_val;
                        for (rr..N) |cc| {
                            hess.mat[rr][cc] += sd_val * (scale * dfdp[cc]);
                        }
                    }
                }
                for (0..N) |rr| {
                    for ((rr + 1)..N) |cc| {
                        hess.mat[cc][rr] = hess.mat[rr][cc];
                    }
                }
            }

            const FactoredHess = union(enum) {
                chol: lagomath.linsolve.CholeskyStack(N, SolverF),
                lu: lagomath.linsolve.LUStack(N, SolverF),
                invalid,
            };

            const factored: FactoredHess = if (!hess_valid)
                .invalid
            else if (lagomath.linsolve.factorCholeskyStack(N, SolverF, hess)) |chol|
                .{ .chol = chol }
            else |_| if (lagomath.linsolve.factorLUStack(N, SolverF, hess)) |lu|
                .{ .lu = lu }
            else |_|
                .invalid;

            hess_valid = factored != .invalid;

            var iter: i32 = 0;
            var ftol: SolverF = 0.0;
            var xtol: SolverF = 0.0;
            var converged = false;
            var cost: SolverF = 0.0;

            while (iter < self.max_iter and hess_valid) {
                var mean_def: SolverF = 0.0;
                var norm_def: SolverF = 1.0;
                const cur_valid = self.evalIcgnCost(
                    SHAPE,
                    cx,
                    cy,
                    ss_ref,
                    ss_def,
                    interp_def,
                    self.params[0..N],
                    mean_ref,
                    norm_ref,
                    &mean_def,
                    &norm_def,
                    &cost,
                );
                if (!cur_valid) {
                    break;
                }

                var grad = VecN.initZeros();
                const inv_norm_ref: SolverF = if (self.corr_crit == .ssd)
                    1.0
                else
                    1.0 / norm_ref;
                const inv_norm_def: SolverF = if (self.corr_crit == .ssd)
                    1.0
                else
                    1.0 / norm_def;

                for (0..ss_def.num_px) |ii| {
                    const ref_v = if (self.corr_crit == .ssd)
                        ss_ref.vals[ii]
                    else
                        (ss_ref.vals[ii] - mean_ref) * inv_norm_ref;
                    const def_v = if (self.corr_crit == .ssd)
                        ss_def.vals[ii]
                    else
                        (ss_def.vals[ii] - mean_def) * inv_norm_def;
                    const resid = def_v - ref_v;
                    const base = ii * N;
                    for (0..N) |jj| {
                        grad.set(jj, grad.get(jj) + self.steepest_descent[base + jj] * resid);
                    }
                }

                const dp_vec = switch (factored) {
                    .chol => |chol| lagomath.linsolve.solveCholeskyFactoredStack(
                        N,
                        SolverF,
                        chol,
                        grad,
                    ) catch VecN.initZeros(),
                    .lu => |lu| lagomath.linsolve.solveLUFactoredStack(
                        N,
                        SolverF,
                        lu,
                        grad,
                    ) catch VecN.initZeros(),
                    .invalid => unreachable,
                };
                for (0..N) |ii| {
                    self.delta_p[ii] = dp_vec.get(ii);
                }

                shapefunc.composeInverse(
                    SolverF,
                    SHAPE,
                    self.params[0..N],
                    self.delta_p[0..N],
                    self.trial_p[0..N],
                );
                var trial_cost: SolverF = 0.0;
                var dummy_mean: SolverF = 0.0;
                var dummy_norm: SolverF = 1.0;
                var trial_valid = self.evalIcgnCost(
                    SHAPE,
                    cx,
                    cy,
                    ss_ref,
                    ss_def,
                    interp_def,
                    self.trial_p[0..N],
                    mean_ref,
                    norm_ref,
                    &dummy_mean,
                    &dummy_norm,
                    &trial_cost,
                );

                var backtrack: usize = 0;
                while ((!trial_valid or trial_cost > cost) and backtrack < 8) {
                    for (0..N) |ii| {
                        self.delta_p[ii] *= 0.5;
                    }
                    shapefunc.composeInverse(
                        SolverF,
                        SHAPE,
                        self.params[0..N],
                        self.delta_p[0..N],
                        self.trial_p[0..N],
                    );
                    trial_valid = self.evalIcgnCost(
                        SHAPE,
                        cx,
                        cy,
                        ss_ref,
                        ss_def,
                        interp_def,
                        self.trial_p[0..N],
                        mean_ref,
                        norm_ref,
                        &dummy_mean,
                        &dummy_norm,
                        &trial_cost,
                    );
                    backtrack += 1;
                }

                if (!trial_valid or !std.math.isFinite(trial_cost) or trial_cost > cost) {
                    @memcpy(self.trial_p[0..N], self.params[0..N]);
                    @memset(self.delta_p[0..N], 0.0);
                    trial_cost = cost;
                }

                var dp_sq: SolverF = 0.0;
                var p_sq: SolverF = 0.0;
                for (0..N) |ii| {
                    dp_sq += self.delta_p[ii] * self.delta_p[ii];
                    p_sq += self.params[ii] * self.params[ii];
                }
                xtol = @sqrt(dp_sq) / (@sqrt(p_sq) + 1e-10);
                ftol = @abs(trial_cost - cost) / (@abs(cost) + 1e-10);
                @memcpy(self.params[0..N], self.trial_p[0..N]);
                cost = trial_cost;

                converged = xtol < self.precision and ftol < self.precision;
                const good_enough = 1.0 - 0.5 * cost > self.threshold;
                iter += 1;
                const accept_conv = self.corr_crit == .ssd or
                    !check_on_thresh or
                    good_enough;
                if (converged and accept_conv) {
                    break;
                }
            }

            var res = OptResult{};
            const disp = shapefunc.getDisplacement(
                SolverF,
                SHAPE,
                0.0,
                0.0,
                self.params[0..N],
            );
            res.u = @floatCast(disp.x);
            res.v = @floatCast(disp.y);
            res.iter = iter;
            res.ftol = @floatCast(ftol);
            res.xtol = @floatCast(xtol);
            for (0..MAX_PARAMS) |kk| {
                res.p[kk] = @floatCast(self.params[kk]);
            }
            const zncc_val = subset_mod.zncc(SolverF, ss_ref.vals, ss_def.vals);
            res.cost = @floatCast(zncc_val);
            res.converged = converged;

            const max_u: f64 = @floatFromInt(interp_def.pxHori());
            const max_v: f64 = @floatFromInt(interp_def.pxVert());
            const in_bounds = std.math.isFinite(res.u) and std.math.isFinite(res.v) and
                @abs(res.u) <= max_u and @abs(res.v) <= max_v;
            res.valid_match = in_bounds and zncc_val >= self.threshold;
            return res;
        }

        fn evalIcgnCost(
            self: *const Self,
            comptime SHAPE: config.ShapeFunc,
            cx: SolverF,
            cy: SolverF,
            ss_ref: *const subset_mod.Subset(SolverF, true),
            ss_def: *subset_mod.Subset(SolverF, true),
            interp_def: *const interp_mod.Interpolator(InterpF),
            params: []const SolverF,
            mean_ref: SolverF,
            norm_ref: SolverF,
            mean_def_out: *SolverF,
            norm_def_out: *SolverF,
            cost_out: *SolverF,
        ) bool {
            for (0..ss_def.num_px) |ii| {
                const warped = shapefunc.warpPixel(
                    SolverF,
                    SHAPE,
                    ss_ref.x[ii],
                    ss_ref.y[ii],
                    params,
                );
                ss_def.x[ii] = warped.x;
                ss_def.y[ii] = warped.y;
                ss_def.vals[ii] = @floatCast(
                    interp_def.eval(@floatCast(cx + warped.x), @floatCast(cy + warped.y)),
                );
            }

            var mean_def: SolverF = 0.0;
            var norm_def: SolverF = 1.0;
            if (self.corr_crit == .znssd) {
                const st = computeSubsetStats(ss_def.vals);
                mean_def = st.mean;
                norm_def = st.norm;
            } else if (self.corr_crit == .nssd) {
                norm_def = computeSubsetL2Norm(ss_def.vals);
            }
            mean_def_out.* = mean_def;
            norm_def_out.* = norm_def;

            if (norm_ref <= 1e-12 or norm_def <= 1e-12) {
                cost_out.* = 2.0;
                return false;
            }

            var cost: SolverF = 0.0;
            if (self.corr_crit == .ssd) {
                for (0..ss_def.num_px) |ii| {
                    const resid = ss_def.vals[ii] - ss_ref.vals[ii];
                    cost += resid * resid;
                }
            } else {
                const inv_ref = 1.0 / norm_ref;
                const inv_def = 1.0 / norm_def;
                for (0..ss_def.num_px) |ii| {
                    const ref_v = (ss_ref.vals[ii] - mean_ref) * inv_ref;
                    const def_v = (ss_def.vals[ii] - mean_def) * inv_def;
                    const resid = def_v - ref_v;
                    cost += resid * resid;
                }
            }

            cost_out.* = cost;
            return std.math.isFinite(cost);
        }

        fn solveFalmShape(
            self: *Self,
            comptime SHAPE: config.ShapeFunc,
            cx_in: f64,
            cy_in: f64,
            ss_ref: *const subset_mod.Subset(SolverF, true),
            ss_def: *subset_mod.Subset(SolverF, true),
            interp_def: *const interp_mod.Interpolator(InterpF),
            check_on_thresh: bool,
        ) OptResult {
            const N = comptime config.numShapeParams(SHAPE);
            const cx: SolverF = @floatCast(cx_in);
            const cy: SolverF = @floatCast(cy_in);
            var iter: i32 = 0;
            var ftol: SolverF = 0.0;
            var xtol: SolverF = 0.0;
            var lambda: SolverF = 0.01;
            var cost_valid = true;
            var converged = false;

            while (iter < self.max_iter) {
                var costp: SolverF = 0.0;
                var costpdp: SolverF = 0.0;
                cost_valid = self.falmStep(
                    SHAPE,
                    cx,
                    cy,
                    ss_ref,
                    ss_def,
                    interp_def,
                    lambda,
                    &costp,
                    &costpdp,
                );
                if (!cost_valid) {
                    break;
                }

                if (costp < costpdp) {
                    lambda *= 2.0;
                } else {
                    lambda *= 0.5;
                    @memcpy(self.params[0..N], self.trial_p[0..N]);
                }

                var dp_sq: SolverF = 0.0;
                var p_sq: SolverF = 0.0;
                for (0..N) |ii| {
                    dp_sq += self.delta_p[ii] * self.delta_p[ii];
                    p_sq += self.params[ii] * self.params[ii];
                }
                xtol = @sqrt(dp_sq) / (@sqrt(p_sq) + 1e-10);
                ftol = @abs(costpdp - costp) / (@abs(costp) + 1e-10);

                converged = (xtol < self.precision) and (ftol < self.precision);
                const good_enough = 1.0 - 0.5 * costp > self.threshold;
                if (converged) {
                    if (self.corr_crit == .ssd) {
                        break;
                    }
                    if (!check_on_thresh or good_enough) {
                        break;
                    }
                }
                iter += 1;
            }

            var res = OptResult{};
            const disp = shapefunc.getDisplacement(
                SolverF,
                SHAPE,
                0.0,
                0.0,
                self.params[0..N],
            );
            res.u = @floatCast(disp.x);
            res.v = @floatCast(disp.y);
            res.iter = iter;
            res.ftol = @floatCast(ftol);
            res.xtol = @floatCast(xtol);
            for (0..MAX_PARAMS) |kk| {
                res.p[kk] = @floatCast(self.params[kk]);
            }
            const zncc_val = subset_mod.zncc(SolverF, ss_ref.vals, ss_def.vals);
            res.cost = @floatCast(zncc_val);
            res.converged = converged;

            const max_u: f64 = @floatFromInt(interp_def.pxHori());
            const max_v: f64 = @floatFromInt(interp_def.pxVert());
            const in_bounds = std.math.isFinite(res.u) and std.math.isFinite(res.v) and
                @abs(res.u) <= max_u and @abs(res.v) <= max_v;
            res.valid_match = cost_valid and in_bounds and zncc_val >= self.threshold;
            return res;
        }

        fn falmStep(
            self: *Self,
            comptime SHAPE: config.ShapeFunc,
            cx: SolverF,
            cy: SolverF,
            ss_ref: *const subset_mod.Subset(SolverF, true),
            ss_def: *subset_mod.Subset(SolverF, true),
            interp_def: *const interp_mod.Interpolator(InterpF),
            lambda: SolverF,
            costp_out: *SolverF,
            costpdp_out: *SolverF,
        ) bool {
            const N = comptime config.numShapeParams(SHAPE);
            const MatNN = lagomath.Mat(N, N, SolverF);
            const VecN = lagomath.Vec(N, SolverF);

            var hess = MatNN.initZeros();
            var grad = VecN.initZeros();
            var dfdp: [N]SolverF = undefined;

            const num_px = ss_def.num_px;
            const inv_n: SolverF = 1.0 / @as(SolverF, @floatFromInt(num_px));

            var mean_ref: SolverF = 0.0;
            var mean_def: SolverF = 0.0;
            var sum_sq_ref: SolverF = 0.0;
            var sum_sq_def: SolverF = 0.0;

            for (0..num_px) |ii| {
                const warped = shapefunc.warpPixel(
                    SolverF,
                    SHAPE,
                    ss_ref.x[ii],
                    ss_ref.y[ii],
                    self.params[0..N],
                );
                ss_def.x[ii] = warped.x;
                ss_def.y[ii] = warped.y;
                const iv = interp_def.evalAndDerivs(
                    @floatCast(cx + warped.x),
                    @floatCast(cy + warped.y),
                );
                const iv_f: SolverF = @floatCast(iv.f);
                ss_def.vals[ii] = iv_f;
                self.dfdx[ii] = @floatCast(iv.dfdx);
                self.dfdy[ii] = @floatCast(iv.dfdy);
                mean_ref += ss_ref.vals[ii];
                mean_def += iv_f;
                sum_sq_ref += ss_ref.vals[ii] * ss_ref.vals[ii];
                sum_sq_def += iv_f * iv_f;
            }

            var inv_norm_ref: SolverF = 1.0;
            var inv_norm_def: SolverF = 1.0;
            if (self.corr_crit == .znssd) {
                mean_ref *= inv_n;
                mean_def *= inv_n;
                sum_sq_ref = 0.0;
                sum_sq_def = 0.0;
                for (0..num_px) |ii| {
                    const dr = ss_ref.vals[ii] - mean_ref;
                    const dd = ss_def.vals[ii] - mean_def;
                    sum_sq_ref += dr * dr;
                    sum_sq_def += dd * dd;
                }
                if (sum_sq_def < 1e-12 or sum_sq_ref < 1e-12) {
                    costp_out.* = 2.0;
                    costpdp_out.* = 2.0;
                    return false;
                }
                inv_norm_ref = 1.0 / @sqrt(sum_sq_ref);
                inv_norm_def = 1.0 / @sqrt(sum_sq_def);
            } else if (self.corr_crit == .nssd) {
                mean_ref = 0.0;
                mean_def = 0.0;
                if (sum_sq_def <= 1e-12 or sum_sq_ref <= 1e-12) {
                    costp_out.* = 2.0;
                    costpdp_out.* = 2.0;
                    return false;
                }
                inv_norm_ref = 1.0 / @sqrt(sum_sq_ref);
                inv_norm_def = 1.0 / @sqrt(sum_sq_def);
            } else {
                mean_ref = 0.0;
                mean_def = 0.0;
            }

            const hess_scale: SolverF = if (self.corr_crit == .ssd)
                1.0
            else
                inv_norm_def * inv_norm_def;
            var costp: SolverF = 0.0;

            for (0..num_px) |ii| {
                shapefunc.getDshapeDp(
                    SolverF,
                    SHAPE,
                    ss_def.x[ii],
                    ss_def.y[ii],
                    self.dfdx[ii],
                    self.dfdy[ii],
                    &dfdp,
                );
                const ref_norm = (ss_ref.vals[ii] - mean_ref) * inv_norm_ref;
                const def_norm = (ss_def.vals[ii] - mean_def) * inv_norm_def;
                const diff = ref_norm - def_norm;
                costp += diff * diff;
                const dcost_df = if (self.corr_crit == .ssd)
                    -diff
                else
                    -inv_norm_def * diff;

                for (0..N) |rr| {
                    grad.set(rr, grad.get(rr) + dcost_df * dfdp[rr]);
                    const dfdp_r = dfdp[rr];
                    for (rr..N) |cc| {
                        hess.mat[rr][cc] += hess_scale * dfdp_r * dfdp[cc];
                    }
                }
            }

            for (0..N) |rr| {
                for ((rr + 1)..N) |cc| {
                    hess.mat[cc][rr] = hess.mat[rr][cc];
                }
                hess.mat[rr][rr] += lambda * hess.mat[rr][rr];
            }

            const dp_vec = lagomath.linsolve.solveCholeskyStack(N, SolverF, hess, grad) catch
                lagomath.linsolve.solveLUStack(N, SolverF, hess, grad) catch
                VecN.initZeros();

            for (0..N) |ii| {
                self.delta_p[ii] = dp_vec.get(ii);
                self.trial_p[ii] = self.params[ii] - self.delta_p[ii];
            }

            // Evaluate trial cost at pdp
            var trial_mean_def: SolverF = 0.0;
            var trial_sum_sq_def: SolverF = 0.0;
            for (0..num_px) |ii| {
                const warped = shapefunc.warpPixel(
                    SolverF,
                    SHAPE,
                    ss_ref.x[ii],
                    ss_ref.y[ii],
                    self.trial_p[0..N],
                );
                ss_def.x[ii] = warped.x;
                ss_def.y[ii] = warped.y;
                const val: SolverF = @floatCast(
                    interp_def.eval(@floatCast(cx + warped.x), @floatCast(cy + warped.y)),
                );
                ss_def.vals[ii] = val;
                trial_mean_def += val;
                trial_sum_sq_def += val * val;
            }

            var costpdp: SolverF = 0.0;
            if (self.corr_crit == .ssd) {
                for (0..num_px) |ii| {
                    const diff = ss_ref.vals[ii] - ss_def.vals[ii];
                    costpdp += diff * diff;
                }
            } else if (self.corr_crit == .nssd) {
                if (trial_sum_sq_def <= 1e-12) {
                    costp_out.* = costp;
                    costpdp_out.* = 2.0;
                    return false;
                }
                const inv_trial = 1.0 / @sqrt(trial_sum_sq_def);
                for (0..num_px) |ii| {
                    const diff = ss_ref.vals[ii] * inv_norm_ref -
                        ss_def.vals[ii] * inv_trial;
                    costpdp += diff * diff;
                }
            } else {
                trial_mean_def *= inv_n;
                trial_sum_sq_def = 0.0;
                for (0..num_px) |ii| {
                    const dd = ss_def.vals[ii] - trial_mean_def;
                    trial_sum_sq_def += dd * dd;
                }
                if (trial_sum_sq_def <= 1e-12) {
                    costp_out.* = costp;
                    costpdp_out.* = 2.0;
                    return false;
                }
                const inv_trial = 1.0 / @sqrt(trial_sum_sq_def);
                for (0..num_px) |ii| {
                    const ref_n = (ss_ref.vals[ii] - mean_ref) * inv_norm_ref;
                    const def_n = (ss_def.vals[ii] - trial_mean_def) * inv_trial;
                    const diff = ref_n - def_n;
                    costpdp += diff * diff;
                }
            }

            costp_out.* = costp;
            costpdp_out.* = costpdp;
            return true;
        }
    };
}
