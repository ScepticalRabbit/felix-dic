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
const fourier_mod = @import("fourier.zig");
const interp_mod = @import("interp.zig");
const multiwindow_mod = @import("multiwindow.zig");
const optimizer_mod = @import("optimizer.zig");
const optimizer_simd = @import("optimizer_simd.zig");
const parachunkexec = @import("parachunkexec.zig");
const results_mod = @import("results.zig");
const rg_mod = @import("reliability_scalar.zig");
const stereo_mod = @import("stereo.zig");
const subset_mod = @import("subset.zig");

pub const StereoSeedInfo = struct {
    fundamental: lagomath.Mat(3, 3, f64),
    temporal_u: ?[]const f64 = null,
    temporal_v: ?[]const f64 = null,
};

pub const ScanError = error{
    SeedInactive,
    SeedFailedConvergence,
    SeedNeighborInactive,
    SeedNeighborFailedConvergence,
    OutOfMemory,
};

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

pub fn runRaster(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
    ss_grid: *const subset_mod.SubsetGrid,
    conf: config.Config,
    results_def: *results_mod.ResultArrays,
) !void {
    if (ss_grid.num == 0) {
        return;
    }

    const Ctx = struct {
        allocator: std.mem.Allocator,
        interp_ref: *const interp_mod.Interpolator(InterpF),
        interp_def: *const interp_mod.Interpolator(InterpF),
        ss_grid: *const subset_mod.SubsetGrid,
        conf: config.Config,
        results_def: *results_mod.ResultArrays,

        fn run(ctx_ptr: *anyopaque, _: usize, start_idx: usize, end_idx: usize) void {
            const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const size_x: usize = @intCast(ctx.ss_grid.size_x);
            const size_y: usize = @intCast(ctx.ss_grid.size_y);
            var ss_ref = subset_mod.Subset(SolverF, true).init(
                ctx.allocator,
                size_x,
                size_y,
            ) catch return;
            defer ss_ref.deinit(ctx.allocator);
            var ss_def = subset_mod.Subset(SolverF, true).init(
                ctx.allocator,
                size_x,
                size_y,
            ) catch return;
            defer ss_def.deinit(ctx.allocator);
            var opt = optimizer_mod.Optimizer(InterpF, SolverF).init(
                ctx.allocator,
                ctx.conf.optimizer,
                ctx.conf.shape_func,
                ctx.conf.corr_crit,
                @min(ctx.conf.max_iter, 15),
                ctx.conf.precision,
                ctx.conf.threshold,
                size_x * size_y,
            ) catch return;
            defer opt.deinit(ctx.allocator);

            const win_x: usize = @intCast(@max(2 * ctx.conf.max_disp, ctx.ss_grid.size_x));
            const win_y: usize = @intCast(@max(2 * ctx.conf.max_disp, ctx.ss_grid.size_y));
            var fft_f32: ?fourier_mod.FftWorkspace(f32) = null;
            defer if (fft_f32) |*ws| ws.deinit(ctx.allocator);
            var fft_f64: ?fourier_mod.FftWorkspace(f64) = null;
            defer if (fft_f64) |*ws| ws.deinit(ctx.allocator);
            if (ctx.conf.max_disp > 0) {
                if (ctx.conf.precision_mode.fftIsF32()) {
                    fft_f32 = fourier_mod.FftWorkspace(f32).init(
                        ctx.allocator,
                        win_x,
                        win_y,
                    ) catch return;
                } else {
                    fft_f64 = fourier_mod.FftWorkspace(f64).init(
                        ctx.allocator,
                        win_x,
                        win_y,
                    ) catch return;
                }
            }

            for (start_idx..end_idx) |ss| {
                const cx = ctx.ss_grid.coords[2 * ss];
                const cy = ctx.ss_grid.coords[2 * ss + 1];
                ss_ref.fillFromCentreCoords(InterpF, cx, cy, ctx.interp_ref);
                ss_ref.shiftToLocalCoordinates(cx, cy);
                opt.resetParams();

                var res = optimizer_mod.OptResult{};
                if (ss_ref.sum != 0.0) {
                    if (fft_f32) |*ws| {
                        const peak = ws.singleWindowFftccPeakCentre(
                            InterpF,
                            cx,
                            cy,
                            0.0,
                            0.0,
                            size_x,
                            size_y,
                            ctx.interp_ref,
                            ctx.interp_def,
                        );
                        opt.setRigidDisplacement(peak.peak_x, peak.peak_y);
                    } else if (fft_f64) |*ws| {
                        const peak = ws.singleWindowFftccPeakCentre(
                            InterpF,
                            cx,
                            cy,
                            0.0,
                            0.0,
                            size_x,
                            size_y,
                            ctx.interp_ref,
                            ctx.interp_def,
                        );
                        opt.setRigidDisplacement(peak.peak_x, peak.peak_y);
                    }
                    res = opt.solve(
                        cx,
                        cy,
                        &ss_ref,
                        &ss_def,
                        ctx.interp_ref,
                        ctx.interp_def,
                        false,
                    );
                }
                ctx.results_def.setSubset(res, ss);
            }
        }
    };

    var ctx = Ctx{
        .allocator = allocator,
        .interp_ref = interp_ref,
        .interp_def = interp_def,
        .ss_grid = ss_grid,
        .conf = conf,
        .results_def = results_def,
    };
    try exec.runStaticRange(&ctx, Ctx.run, ss_grid.num);
}

pub fn runMultiwindowRasterScalar(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
    pyramid: *multiwindow_mod.MultiwindowPyramid,
    conf: config.Config,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
) !void {
    try pyramid.calcRigidDisplacements(
        InterpF,
        allocator,
        exec,
        interp_ref,
        interp_def,
        conf.precision_mode.fftIsF32(),
    );
    try runFinestRasterScalar(
        InterpF,
        SolverF,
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

pub fn runFinestRasterScalar(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
    finest: *const multiwindow_mod.WindowLevel,
    conf: config.Config,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
) !void {
    const num_ss = finest.grid.num;
    if (num_ss == 0) {
        return;
    }

    const Ctx = struct {
        allocator: std.mem.Allocator,
        interp_ref: *const interp_mod.Interpolator(InterpF),
        interp_def: *const interp_mod.Interpolator(InterpF),
        finest: *const multiwindow_mod.WindowLevel,
        conf: config.Config,
        results_ref: *const results_mod.ResultArrays,
        results_def: *results_mod.ResultArrays,

        fn run(ctx_ptr: *anyopaque, _: usize, start_idx: usize, end_idx: usize) void {
            const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const ss_grid = &ctx.finest.grid;
            const size_x: usize = @intCast(ss_grid.size_x);
            const size_y: usize = @intCast(ss_grid.size_y);
            var ss_ref = subset_mod.Subset(SolverF, true).init(
                ctx.allocator,
                size_x,
                size_y,
            ) catch return;
            defer ss_ref.deinit(ctx.allocator);
            var ss_def = subset_mod.Subset(SolverF, true).init(
                ctx.allocator,
                size_x,
                size_y,
            ) catch return;
            defer ss_def.deinit(ctx.allocator);
            var opt = optimizer_mod.Optimizer(InterpF, SolverF).init(
                ctx.allocator,
                ctx.conf.optimizer,
                ctx.conf.shape_func,
                ctx.conf.corr_crit,
                @min(ctx.conf.max_iter, 15),
                ctx.conf.precision,
                ctx.conf.threshold,
                size_x * size_y,
            ) catch return;
            defer opt.deinit(ctx.allocator);

            const img_w: f64 = @floatFromInt(ctx.interp_def.pxHori());
            const img_h: f64 = @floatFromInt(ctx.interp_def.pxVert());
            const half_x: f64 = @floatFromInt(@divTrunc(ss_grid.size_x, 2));
            const half_y: f64 = @floatFromInt(@divTrunc(ss_grid.size_y, 2));

            for (start_idx..end_idx) |ss| {
                var res = optimizer_mod.OptResult{};
                if (!ss_grid.active_ss[ss]) {
                    ctx.results_def.setSubset(res, ss);
                    continue;
                }
                const cx = ss_grid.coords[2 * ss];
                const cy = ss_grid.coords[2 * ss + 1];
                const init_u = ctx.finest.u[ss];
                const init_v = ctx.finest.v[ss];
                if (isOutOfFrame(
                    ctx.conf.out_of_frame,
                    cx,
                    cy,
                    init_u,
                    init_v,
                    half_x,
                    half_y,
                    img_w,
                    img_h,
                )) {
                    ctx.results_def.setSubset(res, ss);
                    continue;
                }
                ss_ref.fillFromCentreCoords(InterpF, cx, cy, ctx.interp_ref);
                ss_ref.shiftToLocalCoordinates(cx, cy);
                opt.resetParams();
                opt.setRigidDisplacement(init_u, init_v);

                if (ss_ref.sum != 0.0) {
                    res = opt.solve(
                        cx,
                        cy,
                        &ss_ref,
                        &ss_def,
                        ctx.interp_ref,
                        ctx.interp_def,
                        false,
                    );
                }
                res.u += ctx.results_ref.u[ss];
                res.v += ctx.results_ref.v[ss];
                ctx.results_def.setSubset(res, ss);
            }
        }
    };

    var ctx = Ctx{
        .allocator = allocator,
        .interp_ref = interp_ref,
        .interp_def = interp_def,
        .finest = finest,
        .conf = conf,
        .results_ref = results_ref,
        .results_def = results_def,
    };
    try exec.runStaticRange(&ctx, Ctx.run, num_ss);
}

pub fn runMultiwindowRasterSimd(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
    pyramid: *multiwindow_mod.MultiwindowPyramid,
    conf: config.Config,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
) !void {
    try pyramid.calcRigidDisplacements(
        InterpF,
        allocator,
        exec,
        interp_ref,
        interp_def,
        conf.precision_mode.fftIsF32(),
    );
    try runFinestRasterSimd(
        InterpF,
        SolverF,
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

pub fn runFinestRasterSimd(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
    finest: *const multiwindow_mod.WindowLevel,
    conf: config.Config,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
) !void {
    const num_ss = finest.grid.num;
    if (num_ss == 0) {
        return;
    }

    const OptSimd = optimizer_simd.OptimizerSimd(InterpF, SolverF);
    const S = OptSimd.S;
    const Ctx = struct {
        allocator: std.mem.Allocator,
        interp_ref: *const interp_mod.Interpolator(InterpF),
        interp_def: *const interp_mod.Interpolator(InterpF),
        finest: *const multiwindow_mod.WindowLevel,
        conf: config.Config,
        results_ref: *const results_mod.ResultArrays,
        results_def: *results_mod.ResultArrays,

        fn run(ctx_ptr: *anyopaque, _: usize, start_idx: usize, end_idx: usize) void {
            const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const size_x: usize = @intCast(ctx.finest.grid.size_x);
            const size_y: usize = @intCast(ctx.finest.grid.size_y);
            var opt_simd = OptSimd.init(
                ctx.allocator,
                ctx.conf.shape_func,
                ctx.conf.corr_crit,
                @min(ctx.conf.max_iter, 15),
                ctx.conf.precision,
                ctx.conf.threshold,
                size_x,
                size_y,
            ) catch return;
            defer opt_simd.deinit(ctx.allocator);

            var batch_idx: [S]usize = undefined;
            var cx_arr: [S]f64 = undefined;
            var cy_arr: [S]f64 = undefined;
            var u0_arr: [S]f64 = undefined;
            var v0_arr: [S]f64 = undefined;
            var count: usize = 0;

            const img_w: f64 = @floatFromInt(ctx.interp_def.pxHori());
            const img_h: f64 = @floatFromInt(ctx.interp_def.pxVert());
            const half_x: f64 = @floatFromInt(@divTrunc(ctx.finest.grid.size_x, 2));
            const half_y: f64 = @floatFromInt(@divTrunc(ctx.finest.grid.size_y, 2));

            for (start_idx..end_idx) |ss| {
                if (!ctx.finest.grid.active_ss[ss]) {
                    continue;
                }
                const cx = ctx.finest.grid.coords[2 * ss];
                const cy = ctx.finest.grid.coords[2 * ss + 1];
                const init_u = ctx.finest.u[ss];
                const init_v = ctx.finest.v[ss];
                if (isOutOfFrame(
                    ctx.conf.out_of_frame,
                    cx,
                    cy,
                    init_u,
                    init_v,
                    half_x,
                    half_y,
                    img_w,
                    img_h,
                )) {
                    continue;
                }
                batch_idx[count] = ss;
                cx_arr[count] = cx;
                cy_arr[count] = cy;
                u0_arr[count] = init_u;
                v0_arr[count] = init_v;
                count += 1;

                if (count == S) {
                    const batch_res = opt_simd.solveBatch(
                        cx_arr,
                        cy_arr,
                        u0_arr,
                        v0_arr,
                        ctx.interp_ref,
                        ctx.interp_def,
                    );
                    for (0..S) |ll| {
                        var r = batch_res[ll];
                        const s_id = batch_idx[ll];
                        r.u += ctx.results_ref.u[s_id];
                        r.v += ctx.results_ref.v[s_id];
                        ctx.results_def.setSubset(r, s_id);
                    }
                    count = 0;
                }
            }

            if (count > 0) {
                for (count..S) |ll| {
                    cx_arr[ll] = cx_arr[0];
                    cy_arr[ll] = cy_arr[0];
                    u0_arr[ll] = u0_arr[0];
                    v0_arr[ll] = v0_arr[0];
                }
                const batch_res = opt_simd.solveBatch(
                    cx_arr,
                    cy_arr,
                    u0_arr,
                    v0_arr,
                    ctx.interp_ref,
                    ctx.interp_def,
                );
                for (0..count) |ll| {
                    var r = batch_res[ll];
                    const s_id = batch_idx[ll];
                    r.u += ctx.results_ref.u[s_id];
                    r.v += ctx.results_ref.v[s_id];
                    ctx.results_def.setSubset(r, s_id);
                }
            }
        }
    };

    var ctx = Ctx{
        .allocator = allocator,
        .interp_ref = interp_ref,
        .interp_def = interp_def,
        .finest = finest,
        .conf = conf,
        .results_ref = results_ref,
        .results_def = results_def,
    };
    try exec.runStaticRange(&ctx, Ctx.run, num_ss);
}

pub fn runMultiwindowRasterRepair(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
    pyramid: *multiwindow_mod.MultiwindowPyramid,
    conf: config.Config,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
) !void {
    try pyramid.calcRigidDisplacements(
        InterpF,
        allocator,
        exec,
        interp_ref,
        interp_def,
        conf.precision_mode.fftIsF32(),
    );
    try runFinestRasterRepair(
        InterpF,
        SolverF,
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

pub fn runFinestRasterRepair(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
    finest: *const multiwindow_mod.WindowLevel,
    conf: config.Config,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
) !void {
    // Pass 0: fast 15-iteration SIMD raster pass over all active subsets.
    try runFinestRasterSimd(
        InterpF,
        SolverF,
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

    const RepairItem = struct {
        ss_idx: usize,
        seed_nb: usize,
    };

    const wave = try allocator.alloc(RepairItem, num_ss);
    defer allocator.free(wave);
    const recovered_flags = try allocator.alloc(u8, num_ss);
    defer allocator.free(recovered_flags);
    const tried_mask = try allocator.alloc(bool, num_ss);
    defer allocator.free(tried_mask);
    @memset(tried_mask, false);

    const img_w: f64 = @floatFromInt(interp_def.pxHori());
    const img_h: f64 = @floatFromInt(interp_def.pxVert());
    const half_x: f64 = @floatFromInt(@divTrunc(ss_grid.size_x, 2));
    const half_y: f64 = @floatFromInt(@divTrunc(ss_grid.size_y, 2));

    const OptSimd = optimizer_simd.OptimizerSimd(InterpF, SolverF);
    const S = OptSimd.S;
    const num_params = config.numShapeParams(conf.shape_func);

    const Ctx = struct {
        allocator: std.mem.Allocator,
        interp_ref: *const interp_mod.Interpolator(InterpF),
        interp_def: *const interp_mod.Interpolator(InterpF),
        ss_grid: *const subset_mod.SubsetGrid,
        conf: config.Config,
        num_params: usize,
        wave: []const RepairItem,
        results_ref: *const results_mod.ResultArrays,
        results_def: *results_mod.ResultArrays,
        recovered_flags: []u8,

        fn run(ctx_ptr: *anyopaque, _: usize, start_idx: usize, end_idx: usize) void {
            const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const size_x: usize = @intCast(ctx.ss_grid.size_x);
            const size_y: usize = @intCast(ctx.ss_grid.size_y);
            var opt_simd = OptSimd.init(
                ctx.allocator,
                ctx.conf.shape_func,
                ctx.conf.corr_crit,
                ctx.conf.max_iter,
                ctx.conf.precision,
                ctx.conf.threshold,
                size_x,
                size_y,
            ) catch return;
            defer opt_simd.deinit(ctx.allocator);

            var batch_ss: [S]usize = undefined;
            var cx_arr: [S]f64 = undefined;
            var cy_arr: [S]f64 = undefined;
            var init_p: [S][optimizer_mod.MAX_PARAMS]f64 = undefined;
            var count: usize = 0;

            for (start_idx..end_idx) |wi| {
                const item = ctx.wave[wi];
                const ss = item.ss_idx;
                const nb = item.seed_nb;
                batch_ss[count] = ss;
                cx_arr[count] = ctx.ss_grid.coords[2 * ss];
                cy_arr[count] = ctx.ss_grid.coords[2 * ss + 1];
                init_p[count] = @splat(0.0);
                const nb_off = nb * ctx.num_params;
                for (0..ctx.num_params) |kk| {
                    init_p[count][kk] = ctx.results_def.p[nb_off + kk];
                }
                init_p[count][0] = ctx.results_def.u[nb] - ctx.results_ref.u[nb];
                init_p[count][1] = ctx.results_def.v[nb] - ctx.results_ref.v[nb];
                count += 1;

                if (count == S) {
                    const batch_res = opt_simd.solveBatchWithParams(
                        cx_arr,
                        cy_arr,
                        init_p,
                        ctx.interp_ref,
                        ctx.interp_def,
                    );
                    for (0..S) |ll| {
                        var r = batch_res[ll];
                        const s_id = batch_ss[ll];
                        if (r.valid_match) {
                            r.u += ctx.results_ref.u[s_id];
                            r.v += ctx.results_ref.v[s_id];
                            ctx.results_def.setSubset(r, s_id);
                            ctx.recovered_flags[s_id] = 1;
                        }
                    }
                    count = 0;
                }
            }

            if (count > 0) {
                for (count..S) |ll| {
                    cx_arr[ll] = cx_arr[0];
                    cy_arr[ll] = cy_arr[0];
                    init_p[ll] = init_p[0];
                }
                const batch_res = opt_simd.solveBatchWithParams(
                    cx_arr,
                    cy_arr,
                    init_p,
                    ctx.interp_ref,
                    ctx.interp_def,
                );
                for (0..count) |ll| {
                    var r = batch_res[ll];
                    const s_id = batch_ss[ll];
                    if (r.valid_match) {
                        r.u += ctx.results_ref.u[s_id];
                        r.v += ctx.results_ref.v[s_id];
                        ctx.results_def.setSubset(r, s_id);
                        ctx.recovered_flags[s_id] = 1;
                    }
                }
            }
        }
    };

    // Wavefront repair: grow outward from converged subsets using best-cost 4-neighbour.
    while (true) {
        var wave_len: usize = 0;
        for (0..num_ss) |ss| {
            if (!ss_grid.active_ss[ss] or results_def.valid_match[ss] or tried_mask[ss]) {
                continue;
            }
            const nc = ss_grid.neigh_count[ss];
            var best_nb: ?usize = null;
            var best_cost: f64 = -std.math.inf(f64);
            for (0..nc) |ni| {
                const nb: usize = @intCast(ss_grid.neigh[ss][ni]);
                if (results_def.valid_match[nb]) {
                    const c = results_def.cost[nb];
                    if (best_nb == null or c > best_cost) {
                        best_cost = c;
                        best_nb = nb;
                    }
                }
            }
            if (best_nb) |nb| {
                const init_u = results_def.u[nb] - results_ref.u[nb];
                const init_v = results_def.v[nb] - results_ref.v[nb];
                if (isOutOfFrame(
                    conf.out_of_frame,
                    ss_grid.coords[2 * ss],
                    ss_grid.coords[2 * ss + 1],
                    init_u,
                    init_v,
                    half_x,
                    half_y,
                    img_w,
                    img_h,
                )) {
                    tried_mask[ss] = true;
                    continue;
                }
                tried_mask[ss] = true;
                wave[wave_len] = .{ .ss_idx = ss, .seed_nb = nb };
                wave_len += 1;
            }
        }

        if (wave_len == 0) {
            break;
        }

        @memset(recovered_flags, 0);
        var ctx = Ctx{
            .allocator = allocator,
            .interp_ref = interp_ref,
            .interp_def = interp_def,
            .ss_grid = ss_grid,
            .conf = conf,
            .num_params = num_params,
            .wave = wave[0..wave_len],
            .results_ref = results_ref,
            .results_def = results_def,
            .recovered_flags = recovered_flags,
        };
        try exec.runStaticRange(&ctx, Ctx.run, wave_len);

        var recovered: usize = 0;
        for (wave[0..wave_len]) |item| {
            if (recovered_flags[item.ss_idx] != 0) {
                recovered += 1;
            }
        }
        if (recovered == 0) {
            break;
        }
    }
}

pub fn runMultiwindowOnly(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
    pyramid: *multiwindow_mod.MultiwindowPyramid,
    conf: config.Config,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
) !void {
    try pyramid.calcRigidDisplacements(
        InterpF,
        allocator,
        exec,
        interp_ref,
        interp_def,
        conf.precision_mode.fftIsF32(),
    );

    const finest = pyramid.back();
    const num_ss = finest.grid.num;
    if (num_ss == 0) {
        return;
    }

    const Ctx = struct {
        allocator: std.mem.Allocator,
        interp_ref: *const interp_mod.Interpolator(InterpF),
        interp_def: *const interp_mod.Interpolator(InterpF),
        finest: *const multiwindow_mod.WindowLevel,
        conf: config.Config,
        results_ref: *const results_mod.ResultArrays,
        results_def: *results_mod.ResultArrays,

        fn run(ctx_ptr: *anyopaque, _: usize, start_idx: usize, end_idx: usize) void {
            const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const ss_grid = &ctx.finest.grid;
            const size_x: usize = @intCast(ss_grid.size_x);
            const size_y: usize = @intCast(ss_grid.size_y);
            var ss_ref = subset_mod.Subset(SolverF, true).init(
                ctx.allocator,
                size_x,
                size_y,
            ) catch return;
            defer ss_ref.deinit(ctx.allocator);
            var ss_def = subset_mod.Subset(SolverF, true).init(
                ctx.allocator,
                size_x,
                size_y,
            ) catch return;
            defer ss_def.deinit(ctx.allocator);

            for (start_idx..end_idx) |ss| {
                var res = optimizer_mod.OptResult{};
                if (!ss_grid.active_ss[ss]) {
                    ctx.results_def.setSubset(res, ss);
                    continue;
                }
                res.u = ctx.finest.u[ss];
                res.p[0] = ctx.finest.u[ss];
                res.v = ctx.finest.v[ss];
                res.p[1] = ctx.finest.v[ss];

                const cx = ss_grid.coords[2 * ss];
                const cy = ss_grid.coords[2 * ss + 1];
                ss_ref.fillFromCentreCoords(InterpF, cx, cy, ctx.interp_ref);
                const p_rigid = [2]SolverF{
                    @floatCast(res.p[0]),
                    @floatCast(res.p[1]),
                };
                ss_def.fillFromShapeParams(
                    InterpF,
                    cx,
                    cy,
                    &p_rigid,
                    ctx.interp_def,
                    .rigid,
                );

                const corr: f64 = @floatCast(
                    subset_mod.zncc(SolverF, ss_ref.vals, ss_def.vals),
                );
                res.cost = corr;
                res.converged = true;
                res.valid_match = corr >= ctx.conf.threshold;
                res.u += ctx.results_ref.u[ss];
                res.v += ctx.results_ref.v[ss];
                ctx.results_def.setSubset(res, ss);
            }
        }
    };

    var ctx = Ctx{
        .allocator = allocator,
        .interp_ref = interp_ref,
        .interp_def = interp_def,
        .finest = finest,
        .conf = conf,
        .results_ref = results_ref,
        .results_def = results_def,
    };
    try exec.runStaticRange(&ctx, Ctx.run, num_ss);
}

fn RgWorker(comptime InterpF: type, comptime SolverF: type) type {
    return struct {
        fn task(
            allocator: std.mem.Allocator,
            io: std.Io,
            interp_ref: *const interp_mod.Interpolator(InterpF),
            interp_def: *const interp_mod.Interpolator(InterpF),
            ss_grid: *const subset_mod.SubsetGrid,
            conf: config.Config,
            results_ref: *const results_mod.ResultArrays,
            results_def: *results_mod.ResultArrays,
            queue: *rg_mod.QueueGlobal,
            computed_mask: []std.atomic.Value(u8),
            fft_u: ?[]const f64,
            fft_v: ?[]const f64,
        ) std.Io.Cancelable!void {
            const size_x: usize = @intCast(ss_grid.size_x);
            const size_y: usize = @intCast(ss_grid.size_y);
            var ss_ref = subset_mod.Subset(SolverF, true).init(
                allocator,
                size_x,
                size_y,
            ) catch return;
            defer ss_ref.deinit(allocator);
            var ss_def = subset_mod.Subset(SolverF, true).init(
                allocator,
                size_x,
                size_y,
            ) catch return;
            defer ss_def.deinit(allocator);
            var opt = optimizer_mod.Optimizer(InterpF, SolverF).init(
                allocator,
                conf.optimizer,
                conf.shape_func,
                conf.corr_crit,
                conf.max_iter,
                conf.precision,
                conf.threshold,
                size_x * size_y,
            ) catch return;
            defer opt.deinit(allocator);

            const img_w: f64 = @floatFromInt(interp_def.pxHori());
            const img_h: f64 = @floatFromInt(interp_def.pxVert());
            const half_x: f64 = @floatFromInt(@divTrunc(ss_grid.size_x, 2));
            const half_y: f64 = @floatFromInt(@divTrunc(ss_grid.size_y, 2));

            var temp_neigh: [4]rg_mod.RgPoint = undefined;

            while (queue.pop(io)) |current| {
                var push_count: usize = 0;

                for (ss_grid.neighborsOf(current.idx)) |nidx_i| {
                    const nidx: usize = @intCast(nidx_i);
                    const prev_flag = computed_mask[nidx].swap(1, .acq_rel);
                    if (prev_flag != 0) {
                        continue;
                    }

                    var nres = optimizer_mod.OptResult{};
                    if (!ss_grid.active_ss[nidx]) {
                        results_def.setSubset(nres, nidx);
                        continue;
                    }

                    const cx = ss_grid.coords[2 * nidx];
                    const cy = ss_grid.coords[2 * nidx + 1];
                    ss_ref.fillFromCentreCoords(InterpF, cx, cy, interp_ref);
                    ss_ref.shiftToLocalCoordinates(cx, cy);

                    if (results_def.valid_match[current.idx]) {
                        opt.copyParamsFromNeigh(
                            results_def.p,
                            results_def.cost,
                            results_def.valid_match,
                            ss_grid.neighborsOf(nidx),
                            current.idx,
                        );
                        if (ss_ref.sum != 0.0 and !isOutOfFrame(
                            conf.out_of_frame,
                            cx,
                            cy,
                            @floatCast(opt.params[0]),
                            @floatCast(opt.params[1]),
                            half_x,
                            half_y,
                            img_w,
                            img_h,
                        )) {
                            nres = opt.solve(
                                cx,
                                cy,
                                &ss_ref,
                                &ss_def,
                                interp_ref,
                                interp_def,
                                false,
                            );
                        }
                    } else if (fft_u != null and fft_v != null) {
                        opt.copyParamsFromFft(nidx, fft_u.?, fft_v.?);
                        if (ss_ref.sum != 0.0 and !isOutOfFrame(
                            conf.out_of_frame,
                            cx,
                            cy,
                            @floatCast(opt.params[0]),
                            @floatCast(opt.params[1]),
                            half_x,
                            half_y,
                            img_w,
                            img_h,
                        )) {
                            nres = opt.solve(
                                cx,
                                cy,
                                &ss_ref,
                                &ss_def,
                                interp_ref,
                                interp_def,
                                false,
                            );
                        }
                    }

                    nres.u += results_ref.u[nidx];
                    nres.v += results_ref.v[nidx];
                    results_def.setSubset(nres, nidx);
                    temp_neigh[push_count] = .{ .idx = nidx, .val = nres.cost };
                    push_count += 1;
                }

                queue.pushSlice(io, temp_neigh[0..push_count]) catch return;
            }
        }
    };
}

fn processSeedsAndRunRg(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
    ss_grid: *const subset_mod.SubsetGrid,
    conf: config.Config,
    snapped_seeds: []const config.SeedPoint,
    results_ref: *const results_mod.ResultArrays,
    fft_u: ?[]const f64,
    fft_v: ?[]const f64,
    stereo_info: ?StereoSeedInfo,
    results_def: *results_mod.ResultArrays,
) !void {
    const size_x: usize = @intCast(ss_grid.size_x);
    const size_y: usize = @intCast(ss_grid.size_y);

    const computed_mask = try allocator.alloc(std.atomic.Value(u8), ss_grid.mask.len);
    defer allocator.free(computed_mask);
    for (computed_mask) |*flag| {
        flag.* = std.atomic.Value(u8).init(0);
    }

    var queue = rg_mod.QueueGlobal.init(allocator, exec.workers_num);
    defer queue.deinit();

    // Process seed points and their direct neighbors on the calling thread
    {
        var ss_ref = try subset_mod.Subset(SolverF, true).init(allocator, size_x, size_y);
        defer ss_ref.deinit(allocator);
        var ss_def = try subset_mod.Subset(SolverF, true).init(allocator, size_x, size_y);
        defer ss_def.deinit(allocator);
        var opt = try optimizer_mod.Optimizer(InterpF, SolverF).init(
            allocator,
            conf.optimizer,
            conf.shape_func,
            conf.corr_crit,
            200,
            conf.precision,
            conf.threshold,
            size_x * size_y,
        );
        defer opt.deinit(allocator);

        const win_x: usize = @intCast(@max(2 * conf.max_disp, ss_grid.size_x));
        const win_y: usize = @intCast(@max(2 * conf.max_disp, ss_grid.size_y));

        var fft_f32: ?fourier_mod.FftWorkspace(f32) = null;
        defer if (fft_f32) |*ws| ws.deinit(allocator);
        var fft_f64: ?fourier_mod.FftWorkspace(f64) = null;
        defer if (fft_f64) |*ws| ws.deinit(allocator);

        if (fft_u == null and stereo_info == null) {
            if (conf.precision_mode.fftIsF32()) {
                fft_f32 = try fourier_mod.FftWorkspace(f32).init(allocator, win_x, win_y);
            } else {
                fft_f64 = try fourier_mod.FftWorkspace(f64).init(allocator, win_x, win_y);
            }
        }

        for (snapped_seeds) |seed| {
            const grid_x: usize = @intCast(@divTrunc(seed.x, ss_grid.step));
            const grid_y: usize = @intCast(@divTrunc(seed.y, ss_grid.step));
            const mask_val = ss_grid.mask[grid_y * ss_grid.num_ss_x + grid_x];
            if (mask_val < 0) {
                return ScanError.SeedInactive;
            }
            const idx: usize = @intCast(mask_val);
            if (!ss_grid.active_ss[idx]) {
                return ScanError.SeedInactive;
            }

            const cx = ss_grid.coords[2 * idx];
            const cy = ss_grid.coords[2 * idx + 1];

            ss_ref.fillFromCentreCoords(InterpF, cx, cy, interp_ref);
            ss_ref.shiftToLocalCoordinates(cx, cy);

            if (stereo_info) |sinfo| {
                if (comptime InterpF == f64 and SolverF == f64) {
                    const offset_x = if (sinfo.temporal_u) |tu| tu[idx] else 0.0;
                    const offset_y = if (sinfo.temporal_v) |tv| tv[idx] else 0.0;
                    const epi_x: usize = @intCast(2 * conf.epi_search_distance);
                    const epi_h = 2 * conf.epi_distance_threshold + ss_grid.size_y;
                    const epi_y: usize = @intCast(epi_h);
                    try stereo_mod.getRigidTranslationFromRectifiedFft(
                        allocator,
                        cx,
                        cy,
                        size_x,
                        size_y,
                        epi_x,
                        epi_y,
                        sinfo.fundamental,
                        interp_ref,
                        interp_def,
                        offset_x,
                        offset_y,
                        opt.params[0..opt.num_params],
                    );
                } else {
                    unreachable;
                }
            } else if (fft_u != null and fft_v != null) {
                opt.copyParamsFromFft(idx, fft_u.?, fft_v.?);
            } else {
                const peak = if (fft_f32) |*ws|
                    ws.singleWindowFftccPeakCentre(
                        InterpF,
                        cx,
                        cy,
                        0.0,
                        0.0,
                        size_x,
                        size_y,
                        interp_ref,
                        interp_def,
                    )
                else
                    fft_f64.?.singleWindowFftccPeakCentre(
                        InterpF,
                        cx,
                        cy,
                        0.0,
                        0.0,
                        size_x,
                        size_y,
                        interp_ref,
                        interp_def,
                    );
                opt.setRigidDisplacement(peak.peak_x, peak.peak_y);
            }

            var seed_res = opt.solve(cx, cy, &ss_ref, &ss_def, interp_ref, interp_def, true);
            if (!seed_res.valid_match) {
                return ScanError.SeedFailedConvergence;
            }

            seed_res.u += results_ref.u[idx];
            seed_res.v += results_ref.v[idx];
            results_def.setSubset(seed_res, idx);
            computed_mask[idx].store(1, .release);

            for (ss_grid.neighborsOf(idx)) |nidx_i| {
                const nidx: usize = @intCast(nidx_i);
                if (!ss_grid.active_ss[nidx]) {
                    return ScanError.SeedNeighborInactive;
                }
                const ncx = ss_grid.coords[2 * nidx];
                const ncy = ss_grid.coords[2 * nidx + 1];

                ss_ref.fillFromCentreCoords(InterpF, ncx, ncy, interp_ref);
                ss_ref.shiftToLocalCoordinates(ncx, ncy);
                opt.copyParamsFromNeigh(
                    results_def.p,
                    results_def.cost,
                    results_def.valid_match,
                    ss_grid.neighborsOf(nidx),
                    idx,
                );

                var nres = opt.solve(ncx, ncy, &ss_ref, &ss_def, interp_ref, interp_def, true);
                if (!nres.valid_match) {
                    return ScanError.SeedNeighborFailedConvergence;
                }

                nres.u += results_ref.u[nidx];
                nres.v += results_ref.v[nidx];
                results_def.setSubset(nres, nidx);
                computed_mask[nidx].store(1, .release);
                try queue.pushOne(exec.io, .{ .idx = nidx, .val = nres.cost });
            }
        }
    }

    const Worker = RgWorker(InterpF, SolverF);
    if (exec.workers_num <= 1) {
        try Worker.task(
            allocator,
            exec.io,
            interp_ref,
            interp_def,
            ss_grid,
            conf,
            results_ref,
            results_def,
            &queue,
            computed_mask,
            fft_u,
            fft_v,
        );
    } else {
        var group: std.Io.Group = .init;
        errdefer group.cancel(exec.io);

        const helper_workers = exec.workers_num - 1;
        for (0..helper_workers) |_| {
            group.async(exec.io, Worker.task, .{
                allocator,
                exec.io,
                interp_ref,
                interp_def,
                ss_grid,
                conf,
                results_ref,
                results_def,
                &queue,
                computed_mask,
                fft_u,
                fft_v,
            });
        }
        try Worker.task(
            allocator,
            exec.io,
            interp_ref,
            interp_def,
            ss_grid,
            conf,
            results_ref,
            results_def,
            &queue,
            computed_mask,
            fft_u,
            fft_v,
        );
        try group.await(exec.io);
    }

    try rg_mod.retryBadPoints(
        InterpF,
        SolverF,
        allocator,
        exec,
        interp_ref,
        interp_def,
        ss_grid,
        conf,
        results_ref,
        results_def,
        computed_mask,
    );
}

pub fn runSinglewindowRg(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
    ss_grid: *const subset_mod.SubsetGrid,
    conf: config.Config,
    snapped_seeds: []const config.SeedPoint,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
) !void {
    try processSeedsAndRunRg(
        InterpF,
        SolverF,
        allocator,
        exec,
        interp_ref,
        interp_def,
        ss_grid,
        conf,
        snapped_seeds,
        results_ref,
        null,
        null,
        null,
        results_def,
    );
}

pub fn runSinglewindowRgStereo(
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator(f64),
    interp_def: *const interp_mod.Interpolator(f64),
    ss_grid: *const subset_mod.SubsetGrid,
    conf: config.Config,
    snapped_seeds: []const config.SeedPoint,
    results_ref: *const results_mod.ResultArrays,
    stereo_info: StereoSeedInfo,
    results_def: *results_mod.ResultArrays,
) !void {
    try processSeedsAndRunRg(
        f64,
        f64,
        allocator,
        exec,
        interp_ref,
        interp_def,
        ss_grid,
        conf,
        snapped_seeds,
        results_ref,
        null,
        null,
        stereo_info,
        results_def,
    );
}

pub fn runMultiwindowRg(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
    pyramid: *multiwindow_mod.MultiwindowPyramid,
    conf: config.Config,
    snapped_seeds: []const config.SeedPoint,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
) !void {
    try pyramid.calcRigidDisplacements(
        InterpF,
        allocator,
        exec,
        interp_ref,
        interp_def,
        conf.precision_mode.fftIsF32(),
    );
    const finest = pyramid.back();
    try processSeedsAndRunRg(
        InterpF,
        SolverF,
        allocator,
        exec,
        interp_ref,
        interp_def,
        &finest.grid,
        conf,
        snapped_seeds,
        results_ref,
        finest.u,
        finest.v,
        null,
        results_def,
    );
}
