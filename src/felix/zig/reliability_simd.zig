// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const buildconfig = @import("buildconfig.zig");
const config = @import("config.zig");
const interp_mod = @import("interp.zig");
const multiwindow_mod = @import("multiwindow.zig");
const optimizer_mod = @import("optimizer.zig");
const optimizer_simd = @import("optimizer_simd.zig");
const parachunkexec = @import("parachunkexec.zig");
const results_mod = @import("results.zig");
const rg_mod = @import("reliability_scalar.zig");
const scans = @import("scans.zig");
const stereo_mod = @import("stereo.zig");
const subset_mod = @import("subset.zig");

pub const W: comptime_int = buildconfig.RgSimdWidth;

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

fn rgSimdWorker(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    io: std.Io,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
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

    var opt_simd = optimizer_simd.OptimizerSimdWidth(InterpF, SolverF, W).init(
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

    {
        const size_x: usize = @intCast(ss_grid.size_x);
        const size_y: usize = @intCast(ss_grid.size_y);
        var ss_ref = try subset_mod.Subset(SolverF, true).init(allocator, size_x, size_y);
        defer ss_ref.deinit(allocator);
        var ss_def = try subset_mod.Subset(SolverF, true).init(allocator, size_x, size_y);
        defer ss_def.deinit(allocator);
        var opt = try optimizer_mod.Optimizer(InterpF, SolverF).init(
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
            ss_ref.fillFromCentreCoords(InterpF, cx, cy, interp_ref);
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
        interp_ref: *const interp_mod.Interpolator(InterpF),
        interp_def: *const interp_mod.Interpolator(InterpF),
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
                InterpF,
                SolverF,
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
    interp_ref: *const interp_mod.Interpolator(f64),
    interp_def: *const interp_mod.Interpolator(f64),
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
        var opt = try optimizer_mod.Optimizer(f64, f64).init(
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
            ss_ref.fillFromCentreCoords(f64, cx, cy, interp_ref);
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
        interp_ref: *const interp_mod.Interpolator(f64),
        interp_def: *const interp_mod.Interpolator(f64),
        ss_grid: *const subset_mod.SubsetGrid,
        conf: config.Config,
        results_ref: *const results_mod.ResultArrays,
        results_def: *results_mod.ResultArrays,
        computed_mask: []std.atomic.Value(u8),
        queue: *rg_mod.QueueGlobal,

        fn run(ctx_ptr: *anyopaque, _: usize, _: usize, _: usize) void {
            const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
            rgSimdWorker(
                f64,
                f64,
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
        var ss_ref = try subset_mod.Subset(SolverF, true).init(allocator, size_x, size_y);
        defer ss_ref.deinit(allocator);
        var ss_def = try subset_mod.Subset(SolverF, true).init(allocator, size_x, size_y);
        defer ss_def.deinit(allocator);
        var opt = try optimizer_mod.Optimizer(InterpF, SolverF).init(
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
            ss_ref.fillFromCentreCoords(InterpF, cx, cy, interp_ref);
            ss_ref.shiftToLocalCoordinates(cx, cy);

            const np = opt.num_params;
            if (prev_r.valid_match[idx]) {
                const p_off = idx * prev_r.num_params;
                for (0..np) |pp| {
                    opt.params[pp] = @floatCast(prev_r.p[p_off + pp]);
                }
                opt.params[0] = @floatCast(warm_u[idx]);
                opt.params[1] = @floatCast(warm_v[idx]);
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
        interp_ref: *const interp_mod.Interpolator(InterpF),
        interp_def: *const interp_mod.Interpolator(InterpF),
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
                InterpF,
                SolverF,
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
    try runFinestRastRelSimd(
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

pub fn runFinestRastRelSimd(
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
    // Pass 0: fast 15-iteration S-wide SIMD raster pass.
    try scans.runFinestRasterSimd(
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

    const computed_mask = try allocator.alloc(std.atomic.Value(u8), num_ss);
    defer allocator.free(computed_mask);

    const workers = exec.workers_num;
    var queue = rg_mod.QueueGlobal.init(allocator, workers);
    defer queue.deinit();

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
        interp_ref: *const interp_mod.Interpolator(InterpF),
        interp_def: *const interp_mod.Interpolator(InterpF),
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
                InterpF,
                SolverF,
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
