// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const config = @import("config.zig");
const results_mod = @import("results.zig");
const subset_mod = @import("subset.zig");

pub fn propagateRoi(
    allocator: std.mem.Allocator,
    results_def: *const results_mod.ResultArrays,
    conf: config.Config,
    ss_grid: *const subset_mod.SubsetGrid,
    px_hori: usize,
    px_vert: usize,
) ![]bool {
    const half: isize = @intCast(@divTrunc(conf.subset_size, 2));
    const width_i: isize = @intCast(px_hori);
    const height_i: isize = @intCast(px_vert);

    const roi_out = try allocator.alloc(bool, px_hori * px_vert);
    @memset(roi_out, false);

    for (0..results_def.num_ss) |ii| {
        if (!results_def.valid_match[ii]) {
            continue;
        }
        const new_cx: isize = @intFromFloat(
            @round(ss_grid.coords[2 * ii] + results_def.u[ii]),
        );
        const new_cy: isize = @intFromFloat(
            @round(ss_grid.coords[2 * ii + 1] + results_def.v[ii]),
        );

        var dy: isize = -half;
        while (dy <= half) : (dy += 1) {
            const py = new_cy + dy;
            if (py < 0 or py >= height_i) {
                continue;
            }
            const row_off = @as(usize, @intCast(py)) * px_hori;
            var dx: isize = -half;
            while (dx <= half) : (dx += 1) {
                const px = new_cx + dx;
                if (px < 0 or px >= width_i) {
                    continue;
                }
                roi_out[row_off + @as(usize, @intCast(px))] = true;
            }
        }
    }

    return roi_out;
}
