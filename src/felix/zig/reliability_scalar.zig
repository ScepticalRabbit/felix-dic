// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const config = @import("config.zig");
const interp_mod = @import("interp.zig");
const optimizer_mod = @import("optimizer.zig");
const parachunkexec = @import("parachunkexec.zig");
const results_mod = @import("results.zig");
const subset_mod = @import("subset.zig");

pub const RgPoint = struct {
    idx: usize,
    val: f64,
};

pub const QueueGlobal = struct {
    items: std.ArrayList(RgPoint),
    allocator: std.mem.Allocator,
    mutex: std.Io.Mutex,
    active_threads: std.atomic.Value(isize),

    pub fn init(allocator: std.mem.Allocator, num_threads: usize) QueueGlobal {
        return .{
            .items = .empty,
            .allocator = allocator,
            .mutex = .init,
            .active_threads = std.atomic.Value(isize).init(@intCast(num_threads)),
        };
    }

    pub fn deinit(self: *QueueGlobal) void {
        self.items.deinit(self.allocator);
    }

    fn heapPush(self: *QueueGlobal, pt: RgPoint) !void {
        try self.items.append(self.allocator, pt);
        var idx = self.items.items.len - 1;
        while (idx > 0) {
            const parent = (idx - 1) / 2;
            if (self.items.items[parent].val >= self.items.items[idx].val) {
                break;
            }
            const tmp = self.items.items[parent];
            self.items.items[parent] = self.items.items[idx];
            self.items.items[idx] = tmp;
            idx = parent;
        }
    }

    fn heapPop(self: *QueueGlobal) ?RgPoint {
        const len = self.items.items.len;
        if (len == 0) {
            return null;
        }
        const top = self.items.items[0];
        const last = self.items.pop().?;
        const new_len = self.items.items.len;
        if (new_len == 0) {
            return top;
        }
        self.items.items[0] = last;
        var idx: usize = 0;
        while (true) {
            const left = 2 * idx + 1;
            const right = 2 * idx + 2;
            var largest = idx;
            const slice = self.items.items;
            if (left < new_len and slice[left].val > slice[largest].val) {
                largest = left;
            }
            if (right < new_len and slice[right].val > slice[largest].val) {
                largest = right;
            }
            if (largest == idx) {
                break;
            }
            const tmp = self.items.items[idx];
            self.items.items[idx] = self.items.items[largest];
            self.items.items[largest] = tmp;
            idx = largest;
        }
        return top;
    }

    pub fn pushSlice(self: *QueueGlobal, io: std.Io, points: []const RgPoint) !void {
        if (points.len == 0) {
            return;
        }
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        for (points) |pt| {
            try self.heapPush(pt);
        }
    }

    pub fn pushOne(self: *QueueGlobal, io: std.Io, pt: RgPoint) !void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        try self.heapPush(pt);
    }

    pub fn popBatch(self: *QueueGlobal, io: std.Io, out: []RgPoint) usize {
        {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            var count: usize = 0;
            while (count < out.len) {
                if (self.heapPop()) |pt| {
                    out[count] = pt;
                    count += 1;
                } else {
                    break;
                }
            }
            if (count > 0) {
                return count;
            }
        }

        _ = self.active_threads.fetchSub(1, .acq_rel);
        while (self.active_threads.load(.acquire) > 0) {
            std.atomic.spinLoopHint();
            self.mutex.lockUncancelable(io);
            var count: usize = 0;
            while (count < out.len) {
                if (self.heapPop()) |pt| {
                    out[count] = pt;
                    count += 1;
                } else {
                    break;
                }
            }
            self.mutex.unlock(io);
            if (count > 0) {
                _ = self.active_threads.fetchAdd(1, .acq_rel);
                return count;
            }
        }
        return 0;
    }

    pub fn pop(self: *QueueGlobal, io: std.Io) ?RgPoint {
        {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            if (self.heapPop()) |pt| {
                return pt;
            }
        }

        _ = self.active_threads.fetchSub(1, .acq_rel);
        while (self.active_threads.load(.acquire) > 0) {
            std.atomic.spinLoopHint();
            self.mutex.lockUncancelable(io);
            const maybe_pt = self.heapPop();
            self.mutex.unlock(io);
            if (maybe_pt) |pt| {
                _ = self.active_threads.fetchAdd(1, .acq_rel);
                return pt;
            }
        }
        return null;
    }
};

fn retryWorkerRange(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
    ss_grid: *const subset_mod.SubsetGrid,
    conf: config.Config,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
    successful: []const bool,
    retry_indices: []const usize,
    start_idx: usize,
    end_idx: usize,
) void {
    const size_x: usize = @intCast(ss_grid.size_x);
    const size_y: usize = @intCast(ss_grid.size_y);
    var ss_ref = subset_mod.Subset(SolverF, true).init(allocator, size_x, size_y) catch return;
    defer ss_ref.deinit(allocator);
    var ss_def = subset_mod.Subset(SolverF, true).init(allocator, size_x, size_y) catch return;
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

    for (start_idx..end_idx) |ii| {
        const idx = retry_indices[ii];
        const cx = ss_grid.coords[2 * idx];
        const cy = ss_grid.coords[2 * idx + 1];

        ss_ref.fillFromCentreCoords(InterpF, cx, cy, interp_ref);
        ss_ref.shiftToLocalCoordinates(cx, cy);

        _ = opt.averageParamsFromNeigh(
            results_def.p,
            successful,
            ss_grid.neighborsOf(idx),
        );

        var retry_res = optimizer_mod.OptResult{};
        if (ss_ref.sum != 0.0) {
            retry_res = opt.solve(cx, cy, &ss_ref, &ss_def, interp_ref, interp_def, false);
        }

        if (retry_res.cost > results_def.cost[idx]) {
            retry_res.u += results_ref.u[idx];
            retry_res.v += results_ref.v[idx];
            results_def.setSubset(retry_res, idx);
        }
    }
}

pub fn retryBadPoints(
    comptime InterpF: type,
    comptime SolverF: type,
    allocator: std.mem.Allocator,
    exec: *parachunkexec.ParaChunkExecutor,
    interp_ref: *const interp_mod.Interpolator(InterpF),
    interp_def: *const interp_mod.Interpolator(InterpF),
    ss_grid: *const subset_mod.SubsetGrid,
    conf: config.Config,
    results_ref: *const results_mod.ResultArrays,
    results_def: *results_mod.ResultArrays,
    computed_mask: []const std.atomic.Value(u8),
) !void {
    const successful = try allocator.alloc(bool, ss_grid.num);
    defer allocator.free(successful);
    var retry_indices: std.ArrayList(usize) = .empty;
    defer retry_indices.deinit(allocator);

    const Ctx = struct {
        allocator: std.mem.Allocator,
        interp_ref: *const interp_mod.Interpolator(InterpF),
        interp_def: *const interp_mod.Interpolator(InterpF),
        ss_grid: *const subset_mod.SubsetGrid,
        conf: config.Config,
        results_ref: *const results_mod.ResultArrays,
        results_def: *results_mod.ResultArrays,
        successful: []const bool,
        retry_indices: []const usize,

        fn run(ctx_ptr: *anyopaque, _: usize, start_idx: usize, end_idx: usize) void {
            const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
            retryWorkerRange(
                InterpF,
                SolverF,
                ctx.allocator,
                ctx.interp_ref,
                ctx.interp_def,
                ctx.ss_grid,
                ctx.conf,
                ctx.results_ref,
                ctx.results_def,
                ctx.successful,
                ctx.retry_indices,
                start_idx,
                end_idx,
            );
        }
    };

    var required_neigh: usize = 4;
    while (required_neigh >= 2) : (required_neigh -= 1) {
        @memcpy(successful, results_def.valid_match);
        retry_indices.clearRetainingCapacity();

        for (0..ss_grid.num) |idx| {
            if (computed_mask[idx].load(.acquire) == 0 or
                !ss_grid.active_ss[idx] or
                successful[idx])
            {
                continue;
            }
            var good_count: usize = 0;
            for (ss_grid.neighborsOf(idx)) |nidx_i| {
                if (successful[@intCast(nidx_i)]) {
                    good_count += 1;
                }
            }
            if (good_count >= required_neigh) {
                try retry_indices.append(allocator, idx);
            }
        }

        if (retry_indices.items.len == 0) {
            continue;
        }

        var ctx = Ctx{
            .allocator = allocator,
            .interp_ref = interp_ref,
            .interp_def = interp_def,
            .ss_grid = ss_grid,
            .conf = conf,
            .results_ref = results_ref,
            .results_def = results_def,
            .successful = successful,
            .retry_indices = retry_indices.items,
        };
        try exec.runStaticRange(&ctx, Ctx.run, retry_indices.items.len);
    }
}
