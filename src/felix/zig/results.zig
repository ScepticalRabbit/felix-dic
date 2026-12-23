// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const config = @import("config.zig");
const optimizer_mod = @import("optimizer.zig");
const subset_mod = @import("subset.zig");

pub const ResultArrays = struct {
    num_ss: usize,
    num_params: usize,
    niter: []i32,
    u: []f64,
    v: []f64,
    p: []f64,
    ftol: []f64,
    xtol: []f64,
    cost: []f64,
    conv: []bool,
    valid_match: []bool,
    x_world: ?[]f64 = null,
    y_world: ?[]f64 = null,
    z_world: ?[]f64 = null,
    u_world: ?[]f64 = null,
    v_world: ?[]f64 = null,
    w_world: ?[]f64 = null,
    epi_dist_px: ?[]f64 = null,

    pub fn init(
        allocator: std.mem.Allocator,
        num_ss: usize,
        num_params: usize,
    ) !ResultArrays {
        return initWithStereo(allocator, num_ss, num_params, false);
    }

    pub fn initWithStereo(
        allocator: std.mem.Allocator,
        num_ss: usize,
        num_params: usize,
        stereo: bool,
    ) !ResultArrays {
        const niter = try allocator.alloc(i32, num_ss);
        errdefer allocator.free(niter);
        const u = try allocator.alloc(f64, num_ss);
        errdefer allocator.free(u);
        const v = try allocator.alloc(f64, num_ss);
        errdefer allocator.free(v);
        const p = try allocator.alloc(f64, num_ss * num_params);
        errdefer allocator.free(p);
        const ftol = try allocator.alloc(f64, num_ss);
        errdefer allocator.free(ftol);
        const xtol = try allocator.alloc(f64, num_ss);
        errdefer allocator.free(xtol);
        const cost = try allocator.alloc(f64, num_ss);
        errdefer allocator.free(cost);
        const conv = try allocator.alloc(bool, num_ss);
        errdefer allocator.free(conv);
        const valid_match = try allocator.alloc(bool, num_ss);
        errdefer allocator.free(valid_match);

        var x_world: ?[]f64 = null;
        var y_world: ?[]f64 = null;
        var z_world: ?[]f64 = null;
        var u_world: ?[]f64 = null;
        var v_world: ?[]f64 = null;
        var w_world: ?[]f64 = null;
        var epi_dist_px: ?[]f64 = null;

        errdefer {
            if (x_world) |s| allocator.free(s);
            if (y_world) |s| allocator.free(s);
            if (z_world) |s| allocator.free(s);
            if (u_world) |s| allocator.free(s);
            if (v_world) |s| allocator.free(s);
            if (w_world) |s| allocator.free(s);
            if (epi_dist_px) |s| allocator.free(s);
        }

        if (stereo) {
            x_world = try allocator.alloc(f64, num_ss);
            y_world = try allocator.alloc(f64, num_ss);
            z_world = try allocator.alloc(f64, num_ss);
            u_world = try allocator.alloc(f64, num_ss);
            v_world = try allocator.alloc(f64, num_ss);
            w_world = try allocator.alloc(f64, num_ss);
            epi_dist_px = try allocator.alloc(f64, num_ss);
        }

        var self = ResultArrays{
            .num_ss = num_ss,
            .num_params = num_params,
            .niter = niter,
            .u = u,
            .v = v,
            .p = p,
            .ftol = ftol,
            .xtol = xtol,
            .cost = cost,
            .conv = conv,
            .valid_match = valid_match,
            .x_world = x_world,
            .y_world = y_world,
            .z_world = z_world,
            .u_world = u_world,
            .v_world = v_world,
            .w_world = w_world,
            .epi_dist_px = epi_dist_px,
        };
        self.reset();
        return self;
    }

    pub fn deinit(self: *ResultArrays, allocator: std.mem.Allocator) void {
        allocator.free(self.niter);
        allocator.free(self.u);
        allocator.free(self.v);
        allocator.free(self.p);
        allocator.free(self.ftol);
        allocator.free(self.xtol);
        allocator.free(self.cost);
        allocator.free(self.conv);
        allocator.free(self.valid_match);
        if (self.x_world) |s| allocator.free(s);
        if (self.y_world) |s| allocator.free(s);
        if (self.z_world) |s| allocator.free(s);
        if (self.u_world) |s| allocator.free(s);
        if (self.v_world) |s| allocator.free(s);
        if (self.w_world) |s| allocator.free(s);
        if (self.epi_dist_px) |s| allocator.free(s);
        self.num_ss = 0;
    }

    pub fn reset(self: *ResultArrays) void {
        @memset(self.niter, 0);
        @memset(self.u, 0.0);
        @memset(self.v, 0.0);
        @memset(self.p, 0.0);
        @memset(self.ftol, 0.0);
        @memset(self.xtol, 0.0);
        @memset(self.cost, 0.0);
        @memset(self.conv, false);
        @memset(self.valid_match, false);
        const nan_val = std.math.nan(f64);
        if (self.x_world) |s| @memset(s, nan_val);
        if (self.y_world) |s| @memset(s, nan_val);
        if (self.z_world) |s| @memset(s, nan_val);
        if (self.u_world) |s| @memset(s, nan_val);
        if (self.v_world) |s| @memset(s, nan_val);
        if (self.w_world) |s| @memset(s, nan_val);
        if (self.epi_dist_px) |s| @memset(s, nan_val);
    }

    pub fn copyFrom(self: *ResultArrays, src: ResultArrays) void {
        if (self.u.ptr == src.u.ptr) {
            return;
        }
        @memcpy(self.niter, src.niter);
        @memcpy(self.u, src.u);
        @memcpy(self.v, src.v);
        @memcpy(self.p, src.p);
        @memcpy(self.ftol, src.ftol);
        @memcpy(self.xtol, src.xtol);
        @memcpy(self.cost, src.cost);
        @memcpy(self.conv, src.conv);
        @memcpy(self.valid_match, src.valid_match);
        if (self.x_world != null and src.x_world != null) {
            @memcpy(self.x_world.?, src.x_world.?);
            @memcpy(self.y_world.?, src.y_world.?);
            @memcpy(self.z_world.?, src.z_world.?);
            @memcpy(self.u_world.?, src.u_world.?);
            @memcpy(self.v_world.?, src.v_world.?);
            @memcpy(self.w_world.?, src.w_world.?);
            @memcpy(self.epi_dist_px.?, src.epi_dist_px.?);
        }
    }

    pub fn setSubset(
        self: *ResultArrays,
        res: optimizer_mod.OptResult,
        ss_idx: usize,
    ) void {
        self.niter[ss_idx] = res.iter;
        self.u[ss_idx] = res.u;
        self.v[ss_idx] = res.v;
        self.ftol[ss_idx] = res.ftol;
        self.xtol[ss_idx] = res.xtol;
        self.cost[ss_idx] = res.cost;
        self.conv[ss_idx] = res.converged;
        self.valid_match[ss_idx] = res.valid_match;
        const base = ss_idx * self.num_params;
        @memcpy(self.p[base .. base + self.num_params], res.p[0..self.num_params]);
    }

    pub fn writeToDisk2d(
        self: *const ResultArrays,
        allocator: std.mem.Allocator,
        io: std.Io,
        saveconf: config.SaveConfig,
        ss_grid: *const subset_mod.SubsetGrid,
        filename: []const u8,
    ) !void {
        const dot_idx = std.mem.indexOfScalar(u8, filename, '.') orelse filename.len;
        const stem = filename[0..dot_idx];
        const ext = if (saveconf.binary) ".dic2d" else ".csv";
        const out_path = try std.fmt.allocPrint(
            allocator,
            "{s}/{s}{s}{s}",
            .{ saveconf.basepath, saveconf.prefix, stem, ext },
        );
        defer allocator.free(out_path);

        try std.Io.Dir.cwd().createDirPath(io, saveconf.basepath);
        const file = try std.Io.Dir.cwd().createFile(io, out_path, .{});
        defer file.close(io);

        var out_buf: std.ArrayList(u8) = .empty;
        defer out_buf.deinit(allocator);
        const nan_val = std.math.nan(f64);

        if (saveconf.binary) {
            for (0..ss_grid.num) |ii| {
                const valid = saveconf.output_below_threshold or self.valid_match[ii];
                const out_u = if (valid) self.u[ii] else nan_val;
                const out_v = if (valid) self.v[ii] else nan_val;
                const out_mag = @sqrt(out_u * out_u + out_v * out_v);
                const out_cost = if (valid) self.cost[ii] else nan_val;
                const out_ftol = if (valid) self.ftol[ii] else nan_val;
                const out_xtol = if (valid) self.xtol[ii] else nan_val;

                const ss_x_i32: i32 = @intFromFloat(ss_grid.coords[2 * ii]);
                const ss_y_i32: i32 = @intFromFloat(ss_grid.coords[2 * ii + 1]);
                const conv_u8: u8 = if (self.conv[ii]) 1 else 0;

                try out_buf.appendSlice(allocator, std.mem.asBytes(&ss_x_i32));
                try out_buf.appendSlice(allocator, std.mem.asBytes(&ss_y_i32));
                try out_buf.appendSlice(allocator, std.mem.asBytes(&out_u));
                try out_buf.appendSlice(allocator, std.mem.asBytes(&out_v));
                try out_buf.appendSlice(allocator, std.mem.asBytes(&out_mag));
                try out_buf.appendSlice(allocator, std.mem.asBytes(&conv_u8));
                try out_buf.appendSlice(allocator, std.mem.asBytes(&out_cost));
                try out_buf.appendSlice(allocator, std.mem.asBytes(&out_ftol));
                try out_buf.appendSlice(allocator, std.mem.asBytes(&out_xtol));
                try out_buf.appendSlice(allocator, std.mem.asBytes(&self.niter[ii]));

                if (saveconf.shape_params) {
                    for (0..self.num_params) |pp| {
                        const val = if (valid) self.p[ii * self.num_params + pp] else nan_val;
                        try out_buf.appendSlice(allocator, std.mem.asBytes(&val));
                    }
                }
            }
        } else {
            const delim = saveconf.delimiter;
            const header = try std.fmt.allocPrint(
                allocator,
                "\"subset_x\"{s}\"subset_y\"{s}\"disp_u\"{s}\"disp_v\"{s}" ++
                    "\"disp_mag\"{s}\"converged\"{s}\"cost_zncc\"{s}\"ftol\"{s}" ++
                    "\"xtol\"{s}\"num_iter\"{s}\n",
                .{ delim, delim, delim, delim, delim, delim, delim, delim, delim, delim },
            );
            defer allocator.free(header);
            try out_buf.appendSlice(allocator, header);

            for (0..ss_grid.num) |ii| {
                const valid = saveconf.output_below_threshold or self.valid_match[ii];
                const out_u = if (valid) self.u[ii] else nan_val;
                const out_v = if (valid) self.v[ii] else nan_val;
                const out_mag = @sqrt(out_u * out_u + out_v * out_v);
                const out_cost = if (valid) self.cost[ii] else nan_val;
                const out_ftol = if (valid) self.ftol[ii] else nan_val;
                const out_xtol = if (valid) self.xtol[ii] else nan_val;
                const conv_i: i32 = if (self.conv[ii]) 1 else 0;

                const line = try std.fmt.allocPrint(
                    allocator,
                    "{d:.8}{s}{d:.8}{s}{d:.8}{s}{d:.8}{s}{d:.8}{s}{d}{s}" ++
                        "{d:.8}{s}{d:.8}{s}{d:.8}{s}{d}\n",
                    .{
                        ss_grid.coords[2 * ii],
                        delim,
                        ss_grid.coords[2 * ii + 1],
                        delim,
                        out_u,
                        delim,
                        out_v,
                        delim,
                        out_mag,
                        delim,
                        conv_i,
                        delim,
                        out_cost,
                        delim,
                        out_ftol,
                        delim,
                        out_xtol,
                        delim,
                        self.niter[ii],
                    },
                );
                defer allocator.free(line);
                try out_buf.appendSlice(allocator, line);
            }
        }

        try file.writePositionalAll(io, out_buf.items, 0);
    }
};

pub const DicResults = struct {
    num_frames: usize,
    num_ss: usize,
    num_ss_x: usize,
    num_ss_y: usize,
    stereo: bool,
    ss_x: []i32,
    ss_y: []i32,
    u: []f64,
    v: []f64,
    mag: []f64,
    cost: []f64,
    ftol: []f64,
    xtol: []f64,
    niter: []i32,
    converged: []u8,
    disparity_u: ?[]f64 = null,
    disparity_v: ?[]f64 = null,
    disparity_mag: ?[]f64 = null,
    x_mm: ?[]f64 = null,
    y_mm: ?[]f64 = null,
    z_mm: ?[]f64 = null,
    u_mm: ?[]f64 = null,
    v_mm: ?[]f64 = null,
    w_mm: ?[]f64 = null,
    stereo_converged: ?[]u8 = null,
    stereo_cost: ?[]f64 = null,
    stereo_ftol: ?[]f64 = null,
    stereo_xtol: ?[]f64 = null,
    stereo_niter: ?[]i32 = null,
    epi_dist_px: ?[]f64 = null,

    pub fn init(
        allocator: std.mem.Allocator,
        num_frames: usize,
        num_ss: usize,
    ) !DicResults {
        return initWithStereo(allocator, num_frames, num_ss, false);
    }

    pub fn initWithStereo(
        allocator: std.mem.Allocator,
        num_frames: usize,
        num_ss: usize,
        stereo: bool,
    ) !DicResults {
        const total = num_frames * num_ss;
        const ss_x = try allocator.alloc(i32, num_ss);
        errdefer allocator.free(ss_x);
        const ss_y = try allocator.alloc(i32, num_ss);
        errdefer allocator.free(ss_y);
        const u = try allocator.alloc(f64, total);
        errdefer allocator.free(u);
        const v = try allocator.alloc(f64, total);
        errdefer allocator.free(v);
        const mag = try allocator.alloc(f64, total);
        errdefer allocator.free(mag);
        const cost = try allocator.alloc(f64, total);
        errdefer allocator.free(cost);
        const ftol = try allocator.alloc(f64, total);
        errdefer allocator.free(ftol);
        const xtol = try allocator.alloc(f64, total);
        errdefer allocator.free(xtol);
        const niter = try allocator.alloc(i32, total);
        errdefer allocator.free(niter);
        const converged = try allocator.alloc(u8, total);
        errdefer allocator.free(converged);

        var disparity_u: ?[]f64 = null;
        var disparity_v: ?[]f64 = null;
        var disparity_mag: ?[]f64 = null;
        var x_mm: ?[]f64 = null;
        var y_mm: ?[]f64 = null;
        var z_mm: ?[]f64 = null;
        var u_mm: ?[]f64 = null;
        var v_mm: ?[]f64 = null;
        var w_mm: ?[]f64 = null;
        var stereo_converged: ?[]u8 = null;
        var stereo_cost: ?[]f64 = null;
        var stereo_ftol: ?[]f64 = null;
        var stereo_xtol: ?[]f64 = null;
        var stereo_niter: ?[]i32 = null;
        var epi_dist_px: ?[]f64 = null;

        errdefer {
            if (disparity_u) |s| allocator.free(s);
            if (disparity_v) |s| allocator.free(s);
            if (disparity_mag) |s| allocator.free(s);
            if (x_mm) |s| allocator.free(s);
            if (y_mm) |s| allocator.free(s);
            if (z_mm) |s| allocator.free(s);
            if (u_mm) |s| allocator.free(s);
            if (v_mm) |s| allocator.free(s);
            if (w_mm) |s| allocator.free(s);
            if (stereo_converged) |s| allocator.free(s);
            if (stereo_cost) |s| allocator.free(s);
            if (stereo_ftol) |s| allocator.free(s);
            if (stereo_xtol) |s| allocator.free(s);
            if (stereo_niter) |s| allocator.free(s);
            if (epi_dist_px) |s| allocator.free(s);
        }

        if (stereo) {
            disparity_u = try allocator.alloc(f64, total);
            disparity_v = try allocator.alloc(f64, total);
            disparity_mag = try allocator.alloc(f64, total);
            x_mm = try allocator.alloc(f64, total);
            y_mm = try allocator.alloc(f64, total);
            z_mm = try allocator.alloc(f64, total);
            u_mm = try allocator.alloc(f64, total);
            v_mm = try allocator.alloc(f64, total);
            w_mm = try allocator.alloc(f64, total);
            stereo_converged = try allocator.alloc(u8, total);
            stereo_cost = try allocator.alloc(f64, total);
            stereo_ftol = try allocator.alloc(f64, total);
            stereo_xtol = try allocator.alloc(f64, total);
            stereo_niter = try allocator.alloc(i32, total);
            epi_dist_px = try allocator.alloc(f64, total);
        }

        return DicResults{
            .num_frames = num_frames,
            .num_ss = num_ss,
            .num_ss_x = 0,
            .num_ss_y = 0,
            .stereo = stereo,
            .ss_x = ss_x,
            .ss_y = ss_y,
            .u = u,
            .v = v,
            .mag = mag,
            .cost = cost,
            .ftol = ftol,
            .xtol = xtol,
            .niter = niter,
            .converged = converged,
            .disparity_u = disparity_u,
            .disparity_v = disparity_v,
            .disparity_mag = disparity_mag,
            .x_mm = x_mm,
            .y_mm = y_mm,
            .z_mm = z_mm,
            .u_mm = u_mm,
            .v_mm = v_mm,
            .w_mm = w_mm,
            .stereo_converged = stereo_converged,
            .stereo_cost = stereo_cost,
            .stereo_ftol = stereo_ftol,
            .stereo_xtol = stereo_xtol,
            .stereo_niter = stereo_niter,
            .epi_dist_px = epi_dist_px,
        };
    }

    pub fn deinit(self: *DicResults, allocator: std.mem.Allocator) void {
        allocator.free(self.ss_x);
        allocator.free(self.ss_y);
        allocator.free(self.u);
        allocator.free(self.v);
        allocator.free(self.mag);
        allocator.free(self.cost);
        allocator.free(self.ftol);
        allocator.free(self.xtol);
        allocator.free(self.niter);
        allocator.free(self.converged);
        if (self.disparity_u) |s| allocator.free(s);
        if (self.disparity_v) |s| allocator.free(s);
        if (self.disparity_mag) |s| allocator.free(s);
        if (self.x_mm) |s| allocator.free(s);
        if (self.y_mm) |s| allocator.free(s);
        if (self.z_mm) |s| allocator.free(s);
        if (self.u_mm) |s| allocator.free(s);
        if (self.v_mm) |s| allocator.free(s);
        if (self.w_mm) |s| allocator.free(s);
        if (self.stereo_converged) |s| allocator.free(s);
        if (self.stereo_cost) |s| allocator.free(s);
        if (self.stereo_ftol) |s| allocator.free(s);
        if (self.stereo_xtol) |s| allocator.free(s);
        if (self.stereo_niter) |s| allocator.free(s);
        if (self.epi_dist_px) |s| allocator.free(s);
        self.num_frames = 0;
        self.num_ss = 0;
    }

    pub fn storeStereoFrame(
        self: *DicResults,
        frame: usize,
        temporal: *const ResultArrays,
        stereo_res: *const ResultArrays,
        grid: *const subset_mod.SubsetGrid,
        saveconf: config.SaveConfig,
    ) void {
        self.storeFrame(frame, temporal, grid, saveconf);
        const offset = frame * self.num_ss;
        const nan_val = std.math.nan(f64);
        for (0..self.num_ss) |ii| {
            const temp_ok = saveconf.output_below_threshold or temporal.valid_match[ii];
            const st_ok = saveconf.output_below_threshold or stereo_res.valid_match[ii];
            const out_u = if (temp_ok) stereo_res.u[ii] else nan_val;
            const out_v = if (temp_ok) stereo_res.v[ii] else nan_val;
            self.disparity_u.?[offset + ii] = out_u;
            self.disparity_v.?[offset + ii] = out_v;
            self.disparity_mag.?[offset + ii] = @sqrt(out_u * out_u + out_v * out_v);
            self.u_mm.?[offset + ii] = if (temp_ok) stereo_res.u_world.?[ii] else nan_val;
            self.v_mm.?[offset + ii] = if (temp_ok) stereo_res.v_world.?[ii] else nan_val;
            self.w_mm.?[offset + ii] = if (temp_ok) stereo_res.w_world.?[ii] else nan_val;
            self.x_mm.?[offset + ii] = if (st_ok) stereo_res.x_world.?[ii] else nan_val;
            self.y_mm.?[offset + ii] = if (st_ok) stereo_res.y_world.?[ii] else nan_val;
            self.z_mm.?[offset + ii] = if (st_ok) stereo_res.z_world.?[ii] else nan_val;
            self.stereo_converged.?[offset + ii] = if (stereo_res.conv[ii]) 1 else 0;
            self.stereo_cost.?[offset + ii] = if (st_ok) stereo_res.cost[ii] else nan_val;
            self.stereo_ftol.?[offset + ii] = if (st_ok) stereo_res.ftol[ii] else nan_val;
            self.stereo_xtol.?[offset + ii] = if (st_ok) stereo_res.xtol[ii] else nan_val;
            self.stereo_niter.?[offset + ii] = stereo_res.niter[ii];
            self.epi_dist_px.?[offset + ii] = stereo_res.epi_dist_px.?[ii];
        }
    }

    pub fn setCoordinates(self: *DicResults, grid: *const subset_mod.SubsetGrid) void {
        self.num_ss_x = grid.num_ss_x;
        self.num_ss_y = grid.num_ss_y;
        for (0..self.num_ss) |ii| {
            self.ss_x[ii] = @intFromFloat(grid.coords[2 * ii]);
            self.ss_y[ii] = @intFromFloat(grid.coords[2 * ii + 1]);
        }
    }

    pub fn storeFrame(
        self: *DicResults,
        frame: usize,
        source: *const ResultArrays,
        grid: *const subset_mod.SubsetGrid,
        saveconf: config.SaveConfig,
    ) void {
        if (frame == 0) {
            self.setCoordinates(grid);
        }
        const offset = frame * self.num_ss;
        const nan_val = std.math.nan(f64);
        for (0..self.num_ss) |ii| {
            const valid = saveconf.output_below_threshold or source.valid_match[ii];
            const out_u = if (valid) source.u[ii] else nan_val;
            const out_v = if (valid) source.v[ii] else nan_val;
            self.u[offset + ii] = out_u;
            self.v[offset + ii] = out_v;
            self.mag[offset + ii] = @sqrt(out_u * out_u + out_v * out_v);
            self.converged[offset + ii] = if (source.conv[ii]) 1 else 0;
            self.cost[offset + ii] = if (valid) source.cost[ii] else nan_val;
            self.ftol[offset + ii] = if (valid) source.ftol[ii] else nan_val;
            self.xtol[offset + ii] = if (valid) source.xtol[ii] else nan_val;
            self.niter[offset + ii] = source.niter[ii];
        }
    }
};
