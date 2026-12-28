// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const config = @import("config.zig");
const interp_mod = @import("interp.zig");
const shapefunc = @import("shapefunc.zig");

pub const SubsetGrid = struct {
    num: usize,
    step: i32,
    size_x: i32,
    size_y: i32,
    num_ss_x: usize,
    num_ss_y: usize,
    num_in_mask: usize,
    coords: []f64,
    mask: []i32,
    neigh: [][4]i32,
    neigh_count: []u8,
    active_ss: []bool,
    active_total: usize,

    pub fn deinit(self: *SubsetGrid, allocator: std.mem.Allocator) void {
        allocator.free(self.coords);
        allocator.free(self.mask);
        allocator.free(self.neigh);
        allocator.free(self.neigh_count);
        allocator.free(self.active_ss);
        self.num = 0;
        self.active_total = 0;
    }

    pub fn clone(self: SubsetGrid, allocator: std.mem.Allocator) !SubsetGrid {
        const coords = try allocator.dupe(f64, self.coords);
        errdefer allocator.free(coords);
        const mask = try allocator.dupe(i32, self.mask);
        errdefer allocator.free(mask);
        const neigh = try allocator.dupe([4]i32, self.neigh);
        errdefer allocator.free(neigh);
        const neigh_count = try allocator.dupe(u8, self.neigh_count);
        errdefer allocator.free(neigh_count);
        const active_ss = try allocator.dupe(bool, self.active_ss);
        errdefer allocator.free(active_ss);

        return SubsetGrid{
            .num = self.num,
            .step = self.step,
            .size_x = self.size_x,
            .size_y = self.size_y,
            .num_ss_x = self.num_ss_x,
            .num_ss_y = self.num_ss_y,
            .num_in_mask = self.num_in_mask,
            .coords = coords,
            .mask = mask,
            .neigh = neigh,
            .neigh_count = neigh_count,
            .active_ss = active_ss,
            .active_total = self.active_total,
        };
    }

    pub fn neighborsOf(self: *const SubsetGrid, subset_idx: usize) []const i32 {
        return self.neigh[subset_idx][0..self.neigh_count[subset_idx]];
    }
};

pub fn Subset(comptime T: type, comptime store_coords: bool) type {
    return struct {
        const Self = @This();

        vals: []T,
        x: if (store_coords) []T else void,
        y: if (store_coords) []T else void,
        size_x: usize,
        size_y: usize,
        num_px: usize,
        sum: T,

        pub fn init(allocator: std.mem.Allocator, size_x: usize, size_y: usize) !Self {
            const num_px = size_x * size_y;
            const vals = try allocator.alloc(T, num_px);
            errdefer allocator.free(vals);
            @memset(vals, 0);

            if (store_coords) {
                const x_arr = try allocator.alloc(T, num_px);
                errdefer allocator.free(x_arr);
                const y_arr = try allocator.alloc(T, num_px);
                errdefer allocator.free(y_arr);
                @memset(x_arr, 0.0);
                @memset(y_arr, 0.0);
                return Self{
                    .vals = vals,
                    .x = x_arr,
                    .y = y_arr,
                    .size_x = size_x,
                    .size_y = size_y,
                    .num_px = num_px,
                    .sum = 0,
                };
            } else {
                return Self{
                    .vals = vals,
                    .x = {},
                    .y = {},
                    .size_x = size_x,
                    .size_y = size_y,
                    .num_px = num_px,
                    .sum = 0,
                };
            }
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.vals);
            if (store_coords) {
                allocator.free(self.x);
                allocator.free(self.y);
            }
            self.num_px = 0;
        }

        pub fn shiftToLocalCoordinates(self: *Self, cx: f64, cy: f64) void {
            if (store_coords) {
                const cx_t: T = @floatCast(cx);
                const cy_t: T = @floatCast(cy);
                for (0..self.num_px) |ii| {
                    self.x[ii] -= cx_t;
                    self.y[ii] -= cy_t;
                }
            }
        }

        pub fn fillFromCentreCoords(
            self: *Self,
            comptime InterpF: type,
            cx: f64,
            cy: f64,
            interp: *const interp_mod.Interpolator(InterpF),
        ) void {
            const half_x = @as(f64, @floatFromInt(self.size_x - 1)) * 0.5;
            const half_y = @as(f64, @floatFromInt(self.size_y - 1)) * 0.5;
            var count: usize = 0;
            var sum_val: T = 0;

            for (0..self.size_y) |yy| {
                const px_y = cy + @as(f64, @floatFromInt(yy)) - half_y;
                for (0..self.size_x) |xx| {
                    const px_x = cx + @as(f64, @floatFromInt(xx)) - half_x;
                    if (store_coords) {
                        self.x[count] = @floatCast(px_x);
                        self.y[count] = @floatCast(px_y);
                    }
                    const val: T = @floatCast(
                        interp.eval(@floatCast(px_x), @floatCast(px_y)),
                    );
                    self.vals[count] = val;
                    sum_val += val;
                    count += 1;
                }
            }
            self.sum = sum_val;
        }

        pub fn fillFromShapeParams(
            self: *Self,
            comptime InterpF: type,
            cx: f64,
            cy: f64,
            params: []const T,
            interp: *const interp_mod.Interpolator(InterpF),
            shape_func: config.ShapeFunc,
        ) void {
            const half_x: T = @as(T, @floatFromInt(self.size_x - 1)) * 0.5;
            const half_y: T = @as(T, @floatFromInt(self.size_y - 1)) * 0.5;
            const cx_t: T = @floatCast(cx);
            const cy_t: T = @floatCast(cy);
            var count: usize = 0;
            var sum_val: T = 0;

            for (0..self.size_y) |yy| {
                const rel_y = @as(T, @floatFromInt(yy)) - half_y;
                for (0..self.size_x) |xx| {
                    const rel_x = @as(T, @floatFromInt(xx)) - half_x;
                    const warped = shapefunc.warpPixelRuntime(
                        T,
                        shape_func,
                        rel_x,
                        rel_y,
                        params,
                    );
                    const px_x = warped.x + cx_t;
                    const px_y = warped.y + cy_t;
                    if (store_coords) {
                        self.x[count] = px_x;
                        self.y[count] = px_y;
                    }
                    const val: T = @floatCast(
                        interp.eval(@floatCast(px_x), @floatCast(px_y)),
                    );
                    self.vals[count] = val;
                    sum_val += val;
                    count += 1;
                }
            }
            self.sum = sum_val;
        }
    };
}

pub fn createGrid(
    allocator: std.mem.Allocator,
    img_roi: []const bool,
    ss_step: i32,
    ss_size_x: i32,
    ss_size_y: i32,
    px_hori: usize,
    px_vert: usize,
    partial_subset: f64,
) !SubsetGrid {
    const step_u: usize = @intCast(ss_step);
    const size_x_u: usize = @intCast(ss_size_x);
    const size_y_u: usize = @intCast(ss_size_y);
    const num_ss_x = px_hori / step_u;
    const num_ss_y = px_vert / step_u;
    const num_in_mask = num_ss_x * num_ss_y;

    const mask = try allocator.alloc(i32, num_in_mask);
    errdefer allocator.free(mask);
    @memset(mask, -1);

    const valid_grid = try allocator.alloc(u8, num_in_mask);
    defer allocator.free(valid_grid);
    @memset(valid_grid, 0);

    const min_valid_f = @as(f64, @floatFromInt(size_x_u * size_y_u)) * partial_subset;

    for (0..num_ss_y) |jj| {
        const ss_y = jj * step_u;
        for (0..num_ss_x) |ii| {
            const ss_x = ii * step_u;
            if (ss_x + size_x_u > px_hori or ss_y + size_y_u > px_vert) {
                continue;
            }

            var valid = true;
            var valid_count: usize = 0;

            if (partial_subset == 1.0) {
                row_loop: for (ss_y..(ss_y + size_y_u)) |py| {
                    const row_off = py * px_hori;
                    for (ss_x..(ss_x + size_x_u)) |px| {
                        if (!img_roi[row_off + px]) {
                            valid = false;
                            break :row_loop;
                        }
                    }
                }
            } else {
                for (ss_y..(ss_y + size_y_u)) |py| {
                    const row_off = py * px_hori;
                    for (ss_x..(ss_x + size_x_u)) |px| {
                        if (img_roi[row_off + px]) {
                            valid_count += 1;
                        }
                    }
                }
                valid = @as(f64, @floatFromInt(valid_count)) >= min_valid_f;
            }

            valid_grid[jj * num_ss_x + ii] = if (valid) 1 else 0;
        }
    }

    var total_valid: usize = 0;
    for (0..num_in_mask) |grid_idx| {
        if (valid_grid[grid_idx] != 0) {
            mask[grid_idx] = @intCast(total_valid);
            total_valid += 1;
        }
    }

    const coords = try allocator.alloc(f64, 2 * total_valid);
    errdefer allocator.free(coords);
    const active_ss = try allocator.alloc(bool, total_valid);
    errdefer allocator.free(active_ss);
    @memset(active_ss, true);
    const neigh = try allocator.alloc([4]i32, total_valid);
    errdefer allocator.free(neigh);
    const neigh_count = try allocator.alloc(u8, total_valid);
    errdefer allocator.free(neigh_count);
    @memset(neigh_count, 0);

    const half_x = @as(f64, @floatFromInt(ss_size_x)) * 0.5 - 0.5;
    const half_y = @as(f64, @floatFromInt(ss_size_y)) * 0.5 - 0.5;
    const dx_dirs = [4]isize{ 1, 0, -1, 0 };
    const dy_dirs = [4]isize{ 0, 1, 0, -1 };

    for (0..num_ss_y) |jj| {
        for (0..num_ss_x) |ii| {
            const offset = mask[jj * num_ss_x + ii];
            if (offset < 0) {
                continue;
            }
            const ss_idx: usize = @intCast(offset);
            const ss_x: f64 = @floatFromInt(ii * step_u);
            const ss_y: f64 = @floatFromInt(jj * step_u);
            coords[2 * ss_idx] = ss_x + half_x;
            coords[2 * ss_idx + 1] = ss_y + half_y;

            var count: u8 = 0;
            for (0..4) |dir| {
                const ni: isize = @as(isize, @intCast(ii)) + dx_dirs[dir];
                const nj: isize = @as(isize, @intCast(jj)) + dy_dirs[dir];
                if (ni >= 0 and ni < @as(isize, @intCast(num_ss_x)) and
                    nj >= 0 and nj < @as(isize, @intCast(num_ss_y)))
                {
                    const n_idx = mask[
                        @as(usize, @intCast(nj)) * num_ss_x + @as(usize, @intCast(ni))
                    ];
                    if (n_idx >= 0) {
                        neigh[ss_idx][count] = n_idx;
                        count += 1;
                    }
                }
            }
            neigh_count[ss_idx] = count;
        }
    }

    return SubsetGrid{
        .num = total_valid,
        .step = ss_step,
        .size_x = ss_size_x,
        .size_y = ss_size_y,
        .num_ss_x = num_ss_x,
        .num_ss_y = num_ss_y,
        .num_in_mask = num_in_mask,
        .coords = coords,
        .mask = mask,
        .neigh = neigh,
        .neigh_count = neigh_count,
        .active_ss = active_ss,
        .active_total = total_valid,
    };
}

pub fn zncc(comptime T: type, ref_vals: []const T, def_vals: []const T) T {
    const num_px = ref_vals.len;
    const inv_n: T = 1.0 / @as(T, @floatFromInt(num_px));

    var mean_ref: T = 0.0;
    var mean_def: T = 0.0;
    for (0..num_px) |ii| {
        mean_ref += ref_vals[ii];
        mean_def += def_vals[ii];
    }
    mean_ref *= inv_n;
    mean_def *= inv_n;

    var ref_norm: T = 0.0;
    var def_norm: T = 0.0;
    var corr: T = 0.0;
    for (0..num_px) |ii| {
        const diff_ref = ref_vals[ii] - mean_ref;
        const diff_def = def_vals[ii] - mean_def;
        ref_norm += diff_ref * diff_ref;
        def_norm += diff_def * diff_def;
        corr += diff_ref * diff_def;
    }

    if (ref_norm < 1e-12 or def_norm < 1e-12) {
        return 0.0;
    }
    return corr / @sqrt(ref_norm * def_norm);
}
