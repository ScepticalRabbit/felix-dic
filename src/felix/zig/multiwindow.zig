// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const config = @import("config.zig");
const fourier_mod = @import("fourier.zig");
const interp_mod = @import("interp.zig");
const parachunkexec = @import("parachunkexec.zig");
const subset_mod = @import("subset.zig");

const WeightedVal = struct {
    val: f64,
    weight: f64,
};

fn lessThanWeightedVal(_: void, lhs: WeightedVal, rhs: WeightedVal) bool {
    return lhs.val < rhs.val;
}

fn weightedMedian(vals: []WeightedVal) f64 {
    std.mem.sort(WeightedVal, vals, {}, lessThanWeightedVal);
    var total_w: f64 = 0.0;
    for (vals) |item| {
        total_w += item.weight;
    }
    var accum: f64 = 0.0;
    for (vals) |item| {
        accum += item.weight;
        if (accum >= 0.5 * total_w) {
            return item.val;
        }
    }
    return vals[vals.len - 1].val;
}

const DistCandidate = struct {
    dist_sq: f64,
    idx: i32,
};

fn lessThanDist(_: void, lhs: DistCandidate, rhs: DistCandidate) bool {
    return lhs.dist_sq < rhs.dist_sq;
}

pub const WindowLevel = struct {
    grid: subset_mod.SubsetGrid,
    u: []f64,
    v: []f64,
    peak_amplitude: []f64,
    seed_count: []u8,
    seed_idx: [][4]i32,

    pub fn init(
        allocator: std.mem.Allocator,
        img_roi: []const bool,
        step: i32,
        ss_size: i32,
        px_hori: usize,
        px_vert: usize,
        partial_subset: f64,
    ) !WindowLevel {
        var grid = try subset_mod.createGrid(
            allocator,
            img_roi,
            step,
            ss_size,
            ss_size,
            px_hori,
            px_vert,
            partial_subset,
        );
        errdefer grid.deinit(allocator);

        const u = try allocator.alloc(f64, grid.num);
        errdefer allocator.free(u);
        const v = try allocator.alloc(f64, grid.num);
        errdefer allocator.free(v);
        const peak_amp = try allocator.alloc(f64, grid.num);
        errdefer allocator.free(peak_amp);
        const seed_count = try allocator.alloc(u8, grid.num);
        errdefer allocator.free(seed_count);
        const seed_idx = try allocator.alloc([4]i32, grid.num);
        errdefer allocator.free(seed_idx);

        @memset(u, 0.0);
        @memset(v, 0.0);
        @memset(peak_amp, 0.0);
        @memset(seed_count, 0);
        @memset(seed_idx, .{ -1, -1, -1, -1 });

        return WindowLevel{
            .grid = grid,
            .u = u,
            .v = v,
            .peak_amplitude = peak_amp,
            .seed_count = seed_count,
            .seed_idx = seed_idx,
        };
    }

    pub fn deinit(self: *WindowLevel, allocator: std.mem.Allocator) void {
        self.grid.deinit(allocator);
        allocator.free(self.u);
        allocator.free(self.v);
        allocator.free(self.peak_amplitude);
        allocator.free(self.seed_count);
        allocator.free(self.seed_idx);
    }

    pub fn buildSeedMap(
        self: *WindowLevel,
        allocator: std.mem.Allocator,
        prev_grid: *const subset_mod.SubsetGrid,
    ) !void {
        const prev_step_f: f64 = @floatFromInt(prev_grid.step);
        const max_prev_x: isize = @intCast(prev_grid.num_ss_x);
        const max_prev_y: isize = @intCast(prev_grid.num_ss_y);

        var candidates: std.ArrayList(DistCandidate) = .empty;
        defer candidates.deinit(allocator);

        @memset(self.seed_count, 0);
        @memset(self.seed_idx, .{ -1, -1, -1, -1 });

        for (0..self.grid.num) |ss| {
            if (!self.grid.active_ss[ss]) {
                continue;
            }
            candidates.clearRetainingCapacity();

            const cx = self.grid.coords[2 * ss];
            const cy = self.grid.coords[2 * ss + 1];
            const idx_x: isize = @intFromFloat(@floor(cx / prev_step_f));
            const idx_y: isize = @intFromFloat(@floor(cy / prev_step_f));

            const min_x: usize = @intCast(@max(@as(isize, 0), idx_x - 5));
            const min_y: usize = @intCast(@max(@as(isize, 0), idx_y - 5));
            const max_x: usize = @intCast(@min(max_prev_x, idx_x + 6));
            const max_y: usize = @intCast(@min(max_prev_y, idx_y + 6));

            for (min_y..max_y) |yy| {
                for (min_x..max_x) |xx| {
                    const nss_idx = prev_grid.mask[yy * prev_grid.num_ss_x + xx];
                    if (nss_idx < 0) {
                        continue;
                    }
                    const n_u: usize = @intCast(nss_idx);
                    const dx = prev_grid.coords[2 * n_u] - cx;
                    const dy = prev_grid.coords[2 * n_u + 1] - cy;
                    try candidates.append(allocator, .{
                        .dist_sq = dx * dx + dy * dy,
                        .idx = nss_idx,
                    });
                }
            }

            const num_seeds = @min(@as(usize, 4), candidates.items.len);
            if (num_seeds == 0) {
                continue;
            }
            std.mem.sort(DistCandidate, candidates.items, {}, lessThanDist);
            self.seed_count[ss] = @intCast(num_seeds);
            for (0..num_seeds) |kk| {
                self.seed_idx[ss][kk] = candidates.items[kk].idx;
            }
        }
    }

    fn getDisplacementFromPrev(
        self: *const WindowLevel,
        prev: *const WindowLevel,
        ss: usize,
        cx: f64,
        cy: f64,
    ) [2]f64 {
        const count = self.seed_count[ss];
        if (count == 0) {
            return .{ 0.0, 0.0 };
        }
        const epsilon: f64 = 10.0;
        var w_sum_x: f64 = 0.0;
        var w_sum_y: f64 = 0.0;
        var w_tot: f64 = 0.0;
        for (0..count) |jj| {
            const nidx: usize = @intCast(self.seed_idx[ss][jj]);
            const dx = cx - prev.grid.coords[2 * nidx];
            const dy = cy - prev.grid.coords[2 * nidx + 1];
            const weight = 1.0 / (dx * dx + dy * dy + epsilon);
            w_sum_x += prev.u[nidx] * weight;
            w_sum_y += prev.v[nidx] * weight;
            w_tot += weight;
        }
        return .{ w_sum_x / w_tot, w_sum_y / w_tot };
    }

    fn runFftWorkers(
        comptime Real: type,
        comptime InterpF: type,
        allocator: std.mem.Allocator,
        exec: *parachunkexec.ParaChunkExecutor,
        level: *WindowLevel,
        prev: *const WindowLevel,
        interp_ref: *const interp_mod.Interpolator(InterpF),
        interp_def: *const interp_mod.Interpolator(InterpF),
        window_level: usize,
        search_area: usize,
    ) !void {
        const workers = @max(@as(usize, 1), exec.workers_num);
        const workspaces = try allocator.alloc(fourier_mod.FftWorkspace(Real), workers);
        defer allocator.free(workspaces);

        var init_count: usize = 0;
        errdefer {
            for (0..init_count) |ww| {
                workspaces[ww].deinit(allocator);
            }
        }
        for (0..workers) |ww| {
            workspaces[ww] = try fourier_mod.FftWorkspace(Real).init(
                allocator,
                search_area,
                search_area,
            );
            init_count += 1;
        }
        defer {
            for (0..workers) |ww| {
                workspaces[ww].deinit(allocator);
            }
        }

        const Ctx = struct {
            level: *WindowLevel,
            prev: *const WindowLevel,
            interp_ref: *const interp_mod.Interpolator(InterpF),
            interp_def: *const interp_mod.Interpolator(InterpF),
            workspaces: []fourier_mod.FftWorkspace(Real),
            window_level: usize,

            fn run(
                ctx_ptr: *anyopaque,
                worker_idx: usize,
                start_idx: usize,
                end_idx: usize,
            ) void {
                const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
                const ws = &ctx.workspaces[worker_idx];
                const template_x: usize = @intCast(ctx.level.grid.size_x);
                const template_y: usize = @intCast(ctx.level.grid.size_y);

                for (start_idx..end_idx) |ss| {
                    if (!ctx.level.grid.active_ss[ss]) {
                        continue;
                    }
                    const cx = ctx.level.grid.coords[2 * ss];
                    const cy = ctx.level.grid.coords[2 * ss + 1];
                    const prev_disp = if (ctx.window_level > 0)
                        ctx.level.getDisplacementFromPrev(ctx.prev, ss, cx, cy)
                    else
                        [2]f64{ 0.0, 0.0 };

                    const peak = ws.singleWindowFftccPeakCentre(
                        InterpF,
                        cx,
                        cy,
                        prev_disp[0],
                        prev_disp[1],
                        template_x,
                        template_y,
                        ctx.interp_ref,
                        ctx.interp_def,
                    );
                    ctx.level.peak_amplitude[ss] = peak.max_val;
                    ctx.level.u[ss] = prev_disp[0] + peak.peak_x;
                    ctx.level.v[ss] = prev_disp[1] + peak.peak_y;
                }
            }
        };

        var ctx = Ctx{
            .level = level,
            .prev = prev,
            .interp_ref = interp_ref,
            .interp_def = interp_def,
            .workspaces = workspaces,
            .window_level = window_level,
        };
        const grain = @max(@as(usize, 1), level.grid.num / @max(@as(usize, 1), workers * 4));
        try exec.runDynRange(&ctx, Ctx.run, level.grid.num, grain);
    }

    pub fn calcRigidDisplacements(
        self: *WindowLevel,
        comptime InterpF: type,
        allocator: std.mem.Allocator,
        exec: *parachunkexec.ParaChunkExecutor,
        prev: *const WindowLevel,
        interp_ref: *const interp_mod.Interpolator(InterpF),
        interp_def: *const interp_mod.Interpolator(InterpF),
        window_level: usize,
        num_levels: usize,
        fft_is_f32: bool,
        mwconf: *const config.MultiwindowConfig,
    ) !void {
        if (self.grid.num == 0 or self.grid.active_total == 0) {
            return;
        }

        @memset(self.u, 0.0);
        @memset(self.v, 0.0);
        @memset(self.peak_amplitude, 0.0);

        const search_area: usize = @intCast(mwconf.search_area[window_level]);
        if (fft_is_f32) {
            try runFftWorkers(
                f32,
                InterpF,
                allocator,
                exec,
                self,
                prev,
                interp_ref,
                interp_def,
                window_level,
                search_area,
            );
        } else {
            try runFftWorkers(
                f64,
                InterpF,
                allocator,
                exec,
                self,
                prev,
                interp_ref,
                interp_def,
                window_level,
                search_area,
            );
        }

        if (mwconf.fft_filter and (window_level != num_levels - 1)) {
            try self.removeOutliersVector(
                allocator,
                mwconf.fft_filter_threshold,
                mwconf.fft_filter_radius,
                mwconf.fft_filter_corr_power,
                1e-6,
            );
        }
    }

    pub fn removeOutliersVector(
        self: *WindowLevel,
        allocator: std.mem.Allocator,
        threshold: f64,
        radius: i32,
        corr_power: f64,
        eps: f64,
    ) !void {
        if (self.grid.num == 0) {
            return;
        }

        var max_corr: f64 = -std.math.inf(f64);
        for (self.peak_amplitude) |val| {
            if (val > max_corr) {
                max_corr = val;
            }
        }
        if (max_corr <= eps) {
            return;
        }
        const log_max_corr = std.math.log1p(max_corr);

        const u_new = try allocator.dupe(f64, self.u);
        defer allocator.free(u_new);
        const v_new = try allocator.dupe(f64, self.v);
        defer allocator.free(v_new);

        const rad_u: usize = @intCast(radius);
        const max_neigh = (2 * rad_u + 1) * (2 * rad_u + 1);
        const neigh_u = try allocator.alloc(WeightedVal, max_neigh);
        defer allocator.free(neigh_u);
        const neigh_v = try allocator.alloc(WeightedVal, max_neigh);
        defer allocator.free(neigh_v);
        const residuals = try allocator.alloc(WeightedVal, max_neigh);
        defer allocator.free(residuals);

        const rad_i: isize = @intCast(radius);
        const rad_f: f64 = @floatFromInt(radius);
        const two_rad_sq = 2.0 * rad_f * rad_f;
        const max_x_i: isize = @intCast(self.grid.num_ss_x);
        const max_y_i: isize = @intCast(self.grid.num_ss_y);

        for (0..self.grid.num) |ss| {
            const ss_x: i32 = @intFromFloat(self.grid.coords[2 * ss]);
            const ss_y: i32 = @intFromFloat(self.grid.coords[2 * ss + 1]);
            const idx_x: isize = @intCast(@divTrunc(ss_x, self.grid.step));
            const idx_y: isize = @intCast(@divTrunc(ss_y, self.grid.step));

            const min_x: usize = @intCast(@max(@as(isize, 0), idx_x - rad_i));
            const min_y: usize = @intCast(@max(@as(isize, 0), idx_y - rad_i));
            const max_x: usize = @intCast(@min(max_x_i, idx_x + rad_i + 1));
            const max_y: usize = @intCast(@min(max_y_i, idx_y + rad_i + 1));

            var n_count: usize = 0;
            for (min_y..max_y) |yy| {
                for (min_x..max_x) |xx| {
                    const nss_idx = self.grid.mask[yy * self.grid.num_ss_x + xx];
                    if (nss_idx < 0 or @as(usize, @intCast(nss_idx)) == ss) {
                        continue;
                    }
                    const n_u: usize = @intCast(nss_idx);
                    const dx = @as(f64, @floatFromInt(@as(isize, @intCast(xx)) - idx_x));
                    const dy = @as(f64, @floatFromInt(@as(isize, @intCast(yy)) - idx_y));
                    const spatial_w = @exp(-(dx * dx + dy * dy) / two_rad_sq);
                    const conf_raw = std.math.log1p(self.peak_amplitude[n_u]) / log_max_corr;
                    const confidence = std.math.clamp(conf_raw, 0.0, 1.0);
                    const corr_w = std.math.pow(f64, confidence, corr_power);
                    const weight = spatial_w * corr_w;

                    neigh_u[n_count] = .{ .val = self.u[n_u], .weight = weight };
                    neigh_v[n_count] = .{ .val = self.v[n_u], .weight = weight };
                    n_count += 1;
                }
            }

            if (n_count < 5) {
                continue;
            }

            const med_u = weightedMedian(neigh_u[0..n_count]);
            const med_v = weightedMedian(neigh_v[0..n_count]);

            for (0..n_count) |kk| {
                const du = neigh_u[kk].val - med_u;
                const dv = neigh_v[kk].val - med_v;
                residuals[kk] = .{
                    .val = @sqrt(du * du + dv * dv),
                    .weight = neigh_u[kk].weight,
                };
            }
            const med_res = @max(weightedMedian(residuals[0..n_count]), eps);

            const du0 = self.u[ss] - med_u;
            const dv0 = self.v[ss] - med_v;
            const norm_res = @sqrt(du0 * du0 + dv0 * dv0) / med_res;

            const self_conf = std.math.clamp(
                std.math.log1p(self.peak_amplitude[ss]) / log_max_corr,
                0.0,
                1.0,
            );
            const adaptive_thresh = 1.5 + self_conf * (threshold - 1.5);
            if (norm_res > adaptive_thresh) {
                u_new[ss] = med_u;
                v_new[ss] = med_v;
            }
        }

        @memcpy(self.u, u_new);
        @memcpy(self.v, v_new);
    }
};

pub const MultiwindowPyramid = struct {
    levels: std.ArrayList(WindowLevel),
    mwconf: config.MultiwindowConfig,

    pub fn init(mwconf: config.MultiwindowConfig) MultiwindowPyramid {
        return .{
            .levels = .empty,
            .mwconf = mwconf,
        };
    }

    pub fn deinit(self: *MultiwindowPyramid, allocator: std.mem.Allocator) void {
        for (self.levels.items) |*lvl| {
            lvl.deinit(allocator);
        }
        self.levels.deinit(allocator);
    }

    pub fn back(self: *MultiwindowPyramid) *WindowLevel {
        return &self.levels.items[self.levels.items.len - 1];
    }

    pub fn build(
        self: *MultiwindowPyramid,
        allocator: std.mem.Allocator,
        img_roi: []const bool,
        conf: config.Config,
        px_hori: usize,
        px_vert: usize,
    ) !void {
        for (self.levels.items) |*lvl| {
            lvl.deinit(allocator);
        }
        self.levels.clearRetainingCapacity();

        const num_levels = self.mwconf.overlap.len;
        for (0..num_levels) |lvl_idx| {
            const is_final = (lvl_idx + 1 == num_levels);
            const partial = if (is_final)
                conf.partial_subset
            else
                conf.partial_subset_multiwindow;
            var lvl = try WindowLevel.init(
                allocator,
                img_roi,
                self.mwconf.overlap[lvl_idx],
                self.mwconf.subset_size[lvl_idx],
                px_hori,
                px_vert,
                partial,
            );
            errdefer lvl.deinit(allocator);
            try self.levels.append(allocator, lvl);
        }

        for (1..num_levels) |lvl_idx| {
            try self.levels.items[lvl_idx].buildSeedMap(
                allocator,
                &self.levels.items[lvl_idx - 1].grid,
            );
        }
    }

    pub fn rebuildForNewReference(
        self: *MultiwindowPyramid,
        allocator: std.mem.Allocator,
        img_roi: []const bool,
        final_grid: *const subset_mod.SubsetGrid,
        ref_u: []const f64,
        ref_v: []const f64,
        conf: config.Config,
        px_hori: usize,
        px_vert: usize,
    ) !void {
        for (self.levels.items) |*lvl| {
            lvl.deinit(allocator);
        }
        self.levels.clearRetainingCapacity();

        const total_levels = self.mwconf.overlap.len;
        const coarse_levels = if (total_levels > 1) total_levels - 1 else 0;

        for (0..coarse_levels) |lvl_idx| {
            var lvl = try WindowLevel.init(
                allocator,
                img_roi,
                self.mwconf.overlap[lvl_idx],
                self.mwconf.subset_size[lvl_idx],
                px_hori,
                px_vert,
                conf.partial_subset_multiwindow,
            );
            errdefer lvl.deinit(allocator);
            try self.levels.append(allocator, lvl);
        }
        if (coarse_levels > 1) {
            for (1..coarse_levels) |lvl_idx| {
                try self.levels.items[lvl_idx].buildSeedMap(
                    allocator,
                    &self.levels.items[lvl_idx - 1].grid,
                );
            }
        }

        var cloned_grid = try final_grid.clone(allocator);
        errdefer cloned_grid.deinit(allocator);
        for (0..cloned_grid.num) |ss| {
            if (cloned_grid.active_ss[ss]) {
                cloned_grid.coords[2 * ss] += ref_u[ss];
                cloned_grid.coords[2 * ss + 1] += ref_v[ss];
            }
        }

        const u = try allocator.alloc(f64, cloned_grid.num);
        errdefer allocator.free(u);
        const v = try allocator.alloc(f64, cloned_grid.num);
        errdefer allocator.free(v);
        const peak_amp = try allocator.alloc(f64, cloned_grid.num);
        errdefer allocator.free(peak_amp);
        const seed_count = try allocator.alloc(u8, cloned_grid.num);
        errdefer allocator.free(seed_count);
        const seed_idx = try allocator.alloc([4]i32, cloned_grid.num);
        errdefer allocator.free(seed_idx);

        @memset(u, 0.0);
        @memset(v, 0.0);
        @memset(peak_amp, 0.0);
        @memset(seed_count, 0);
        @memset(seed_idx, .{ -1, -1, -1, -1 });

        var final_level = WindowLevel{
            .grid = cloned_grid,
            .u = u,
            .v = v,
            .peak_amplitude = peak_amp,
            .seed_count = seed_count,
            .seed_idx = seed_idx,
        };
        if (coarse_levels > 0) {
            try final_level.buildSeedMap(
                allocator,
                &self.levels.items[coarse_levels - 1].grid,
            );
        }
        try self.levels.append(allocator, final_level);
    }

    pub fn calcRigidDisplacements(
        self: *MultiwindowPyramid,
        comptime InterpF: type,
        allocator: std.mem.Allocator,
        exec: *parachunkexec.ParaChunkExecutor,
        interp_ref: *const interp_mod.Interpolator(InterpF),
        interp_def: *const interp_mod.Interpolator(InterpF),
        fft_is_f32: bool,
    ) !void {
        const num_levels = self.levels.items.len;
        for (0..num_levels) |lvl_idx| {
            const prev_idx = if (lvl_idx == 0) 0 else lvl_idx - 1;
            const prev_ptr = &self.levels.items[prev_idx];
            try self.levels.items[lvl_idx].calcRigidDisplacements(
                InterpF,
                allocator,
                exec,
                prev_ptr,
                interp_ref,
                interp_def,
                lvl_idx,
                num_levels,
                fft_is_f32,
                &self.mwconf,
            );
        }
    }
};
