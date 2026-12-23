// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const lagomath = @import("lagomath");
const parachunkexec = @import("parachunkexec.zig");
const results_mod = @import("results.zig");
const scalingpolicy = @import("scalingpolicy.zig");
const smooth = @import("smooth.zig");

const Mat22 = lagomath.Mat(2, 2, f64);
const Mat33 = lagomath.Mat(3, 3, f64);
const Vec3 = lagomath.Vec(3, f64);

pub const PolyOrder = smooth.PolyOrder;

pub const StrainForm = enum {
    green,
    almansi,
    hencky,
    biot_euler,
    biot_lagrange,
};

pub const StrainSaveConfig = struct {
    output_results: bool = false,
    basepath: []const u8 = ".",
    binary: bool = false,
    prefix: []const u8 = "strain_",
    delimiter: []const u8 = ",",
    precision: u8 = 8,
};

pub const StrainConfig = struct {
    window_size: usize = 5,
    poly_order: PolyOrder = .q4,
    form: StrainForm = .green,
    partial_window: f64 = 1.0,
    num_threads: usize = 0,
    save: StrainSaveConfig = .{},
};

pub const StrainError = error{
    InvalidWindowSize,
    InvalidPartialWindow,
    DimensionMismatch,
    DuplicateColumnCoordinate,
    OutOfMemory,
};

pub const StrainInput = struct {
    nss_x: usize,
    nss_y: usize,
    num_frames: usize,
    /// Subset x/y pixel coordinates: length is `nss_x * nss_y` for grid layout
    /// or `num_points` when `compact_input == true`.
    ss_x: []const i32,
    ss_y: []const i32,
    /// Optional 3D physical coordinates in mm (len `num_frames * stride`).
    x_mm: ?[]const f64 = null,
    y_mm: ?[]const f64 = null,
    z_mm: ?[]const f64 = null,
    /// Displacements (len `num_frames * stride`). `w` may be null for 2D.
    u: []const f64,
    v: []const f64,
    w: ?[]const f64 = null,
    compact_input: bool = false,
    use_3d_coordinates: bool = false,
    filenames: []const []const u8 = &.{},
};

pub const StrainResults = struct {
    num_frames: usize,
    nss_x: usize,
    nss_y: usize,
    nwindows: usize,
    x: []i32,
    y: []i32,
    x_mm: []f64,
    y_mm: []f64,
    z_mm: []f64,
    def_grad: []f64,
    strain: []f64,
    principal_strain: []f64,
    valid_window: []u8,

    pub fn init(
        allocator: std.mem.Allocator,
        num_frames: usize,
        nss_x: usize,
        nss_y: usize,
    ) !StrainResults {
        const nwindows = nss_x * nss_y;
        const total = num_frames * nwindows;
        const nan_val = std.math.nan(f64);

        const x = try allocator.alloc(i32, total);
        errdefer allocator.free(x);
        const y = try allocator.alloc(i32, total);
        errdefer allocator.free(y);
        const x_mm = try allocator.alloc(f64, total);
        errdefer allocator.free(x_mm);
        const y_mm = try allocator.alloc(f64, total);
        errdefer allocator.free(y_mm);
        const z_mm = try allocator.alloc(f64, total);
        errdefer allocator.free(z_mm);
        const def_grad = try allocator.alloc(f64, total * 6);
        errdefer allocator.free(def_grad);
        const strain_arr = try allocator.alloc(f64, total * 4);
        errdefer allocator.free(strain_arr);
        const principal = try allocator.alloc(f64, total * 2);
        errdefer allocator.free(principal);
        const valid_window = try allocator.alloc(u8, total);
        errdefer allocator.free(valid_window);

        @memset(x, 0);
        @memset(y, 0);
        @memset(x_mm, nan_val);
        @memset(y_mm, nan_val);
        @memset(z_mm, nan_val);
        @memset(def_grad, nan_val);
        @memset(strain_arr, nan_val);
        @memset(principal, nan_val);
        @memset(valid_window, 0);

        return StrainResults{
            .num_frames = num_frames,
            .nss_x = nss_x,
            .nss_y = nss_y,
            .nwindows = nwindows,
            .x = x,
            .y = y,
            .x_mm = x_mm,
            .y_mm = y_mm,
            .z_mm = z_mm,
            .def_grad = def_grad,
            .strain = strain_arr,
            .principal_strain = principal,
            .valid_window = valid_window,
        };
    }

    pub fn deinit(self: *StrainResults, allocator: std.mem.Allocator) void {
        allocator.free(self.x);
        allocator.free(self.y);
        allocator.free(self.x_mm);
        allocator.free(self.y_mm);
        allocator.free(self.z_mm);
        allocator.free(self.def_grad);
        allocator.free(self.strain);
        allocator.free(self.principal_strain);
        allocator.free(self.valid_window);
        self.num_frames = 0;
        self.nwindows = 0;
    }

    pub fn writeFrameToDisk(
        self: *const StrainResults,
        allocator: std.mem.Allocator,
        io: std.Io,
        frame: usize,
        saveconf: StrainSaveConfig,
        filename: []const u8,
    ) !void {
        const dot_idx = std.mem.indexOfScalar(u8, filename, '.') orelse filename.len;
        const stem = filename[0..dot_idx];
        const ext = if (saveconf.binary) ".dic3d" else ".csv";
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

        const base = frame * self.nwindows;

        if (saveconf.binary) {
            for (0..self.nwindows) |ii| {
                const idx = base + ii;
                try out_buf.appendSlice(allocator, std.mem.asBytes(&self.x[idx]));
                try out_buf.appendSlice(allocator, std.mem.asBytes(&self.y[idx]));
                try out_buf.appendSlice(allocator, std.mem.asBytes(&self.x_mm[idx]));
                try out_buf.appendSlice(allocator, std.mem.asBytes(&self.y_mm[idx]));
                try out_buf.appendSlice(allocator, std.mem.asBytes(&self.z_mm[idx]));
                for (0..6) |kk| {
                    try out_buf.appendSlice(
                        allocator,
                        std.mem.asBytes(&self.def_grad[idx * 6 + kk]),
                    );
                }
                for (0..4) |kk| {
                    try out_buf.appendSlice(
                        allocator,
                        std.mem.asBytes(&self.strain[idx * 4 + kk]),
                    );
                }
                for (0..2) |kk| {
                    try out_buf.appendSlice(
                        allocator,
                        std.mem.asBytes(&self.principal_strain[idx * 2 + kk]),
                    );
                }
            }
        } else {
            const d = saveconf.delimiter;
            const header = try std.fmt.allocPrint(
                allocator,
                "\"window_x\"{s}\"window_y\"{s}\"x_mm\"{s}\"y_mm\"{s}\"z_mm\"{s}" ++
                    "\"def_grad_00\"{s}\"def_grad_01\"{s}\"def_grad_10\"{s}" ++
                    "\"def_grad_11\"{s}\"def_grad_20\"{s}\"def_grad_21\"{s}" ++
                    "\"eps_00\"{s}\"eps_01\"{s}\"eps_10\"{s}\"eps_11\"{s}" ++
                    "\"eps1\"{s}\"eps2\"\n",
                .{ d, d, d, d, d, d, d, d, d, d, d, d, d, d, d, d },
            );
            defer allocator.free(header);
            try out_buf.appendSlice(allocator, header);

            for (0..self.nwindows) |ii| {
                const idx = base + ii;
                if (self.valid_window[idx] == 0) {
                    continue;
                }
                const part1 = try std.fmt.allocPrint(
                    allocator,
                    "{d}{s}{d}{s}{d:.8}{s}{d:.8}{s}{d:.8}{s}" ++
                        "{d:.8}{s}{d:.8}{s}{d:.8}{s}{d:.8}{s}{d:.8}{s}{d:.8}{s}",
                    .{
                        self.x[idx],
                        d,
                        self.y[idx],
                        d,
                        self.x_mm[idx],
                        d,
                        self.y_mm[idx],
                        d,
                        self.z_mm[idx],
                        d,
                        self.def_grad[idx * 6 + 0],
                        d,
                        self.def_grad[idx * 6 + 1],
                        d,
                        self.def_grad[idx * 6 + 2],
                        d,
                        self.def_grad[idx * 6 + 3],
                        d,
                        self.def_grad[idx * 6 + 4],
                        d,
                        self.def_grad[idx * 6 + 5],
                        d,
                    },
                );
                defer allocator.free(part1);
                const part2 = try std.fmt.allocPrint(
                    allocator,
                    "{d:.8}{s}{d:.8}{s}{d:.8}{s}{d:.8}{s}{d:.8}{s}{d:.8}\n",
                    .{
                        self.strain[idx * 4 + 0],
                        d,
                        self.strain[idx * 4 + 1],
                        d,
                        self.strain[idx * 4 + 2],
                        d,
                        self.strain[idx * 4 + 3],
                        d,
                        self.principal_strain[idx * 2 + 0],
                        d,
                        self.principal_strain[idx * 2 + 1],
                    },
                );
                defer allocator.free(part2);
                try out_buf.appendSlice(allocator, part1);
                try out_buf.appendSlice(allocator, part2);
            }
        }

        try file.writePositionalAll(io, out_buf.items, 0);
    }
};

fn validateStrainConfig(conf: StrainConfig) StrainError!void {
    if (!(conf.partial_window >= 0.0 and conf.partial_window <= 1.0)) {
        return error.InvalidPartialWindow;
    }
    if (conf.window_size == 0 or conf.window_size % 2 == 0) {
        return error.InvalidWindowSize;
    }
}

fn mat33IsFinite(mat: Mat33) bool {
    for (0..3) |rr| {
        for (0..3) |cc| {
            if (!std.math.isFinite(mat.mat[rr][cc])) {
                return false;
            }
        }
    }
    return true;
}

fn mat33Identity() Mat33 {
    var out = Mat33.initZeros();
    out.mat[0][0] = 1.0;
    out.mat[1][1] = 1.0;
    out.mat[2][2] = 1.0;
    return out;
}

fn mat33Mul(lhs: Mat33, rhs: Mat33) Mat33 {
    return lagomath.matops.mulMatStack(3, 3, 3, f64, lhs, rhs);
}

fn mat33MulTransposeLeft(lhs: Mat33, rhs: Mat33) Mat33 {
    return mat33Mul(lhs.transpose(), rhs);
}

fn mat33MulTransposeRight(lhs: Mat33, rhs: Mat33) Mat33 {
    return mat33Mul(lhs, rhs.transpose());
}

fn computeStrainTensor(comptime FORM: StrainForm, def_grad: Mat33) ?Mat33 {
    const ident = mat33Identity();
    switch (FORM) {
        .green => {
            const c_mat = mat33MulTransposeLeft(def_grad, def_grad);
            var out = Mat33.initZeros();
            for (0..3) |rr| {
                for (0..3) |cc| {
                    out.mat[rr][cc] = 0.5 * (c_mat.mat[rr][cc] - ident.mat[rr][cc]);
                }
            }
            return out;
        },
        .almansi => {
            const b_mat = mat33MulTransposeRight(def_grad, def_grad);
            const b_inv = lagomath.Mat33Ops.invChecked(f64, b_mat, 1e-18) catch return null;
            var out = Mat33.initZeros();
            for (0..3) |rr| {
                for (0..3) |cc| {
                    out.mat[rr][cc] = 0.5 * (ident.mat[rr][cc] - b_inv.mat[rr][cc]);
                }
            }
            return out;
        },
        .hencky => {
            const c_mat = mat33MulTransposeLeft(def_grad, def_grad);
            const eig = lagomath.linsolve.eigenSymStack(3, f64, c_mat) catch return null;
            var scaled = Mat33.initZeros();
            for (0..3) |cc| {
                const lam = eig.values.get(cc);
                if (!(lam > 0.0)) {
                    return null;
                }
                const log_half = 0.5 * @log(lam);
                for (0..3) |rr| {
                    scaled.mat[rr][cc] = eig.vectors.mat[rr][cc] * log_half;
                }
            }
            return mat33MulTransposeRight(scaled, eig.vectors);
        },
        .biot_lagrange => {
            const c_mat = mat33MulTransposeLeft(def_grad, def_grad);
            const eig = lagomath.linsolve.eigenSymStack(3, f64, c_mat) catch return null;
            var scaled = Mat33.initZeros();
            for (0..3) |cc| {
                const lam = eig.values.get(cc);
                if (!(lam >= 0.0)) {
                    return null;
                }
                const root = @sqrt(lam);
                for (0..3) |rr| {
                    scaled.mat[rr][cc] = eig.vectors.mat[rr][cc] * root;
                }
            }
            var out = mat33MulTransposeRight(scaled, eig.vectors);
            for (0..3) |dd| {
                out.mat[dd][dd] -= 1.0;
            }
            return out;
        },
        .biot_euler => {
            const b_mat = mat33MulTransposeRight(def_grad, def_grad);
            const eig = lagomath.linsolve.eigenSymStack(3, f64, b_mat) catch return null;
            var scaled = Mat33.initZeros();
            for (0..3) |cc| {
                const lam = eig.values.get(cc);
                if (!(lam >= 0.0)) {
                    return null;
                }
                const root = @sqrt(lam);
                for (0..3) |rr| {
                    scaled.mat[rr][cc] = eig.vectors.mat[rr][cc] * root;
                }
            }
            var out = mat33MulTransposeRight(scaled, eig.vectors);
            for (0..3) |dd| {
                out.mat[dd][dd] -= 1.0;
            }
            return out;
        },
    }
}

fn computeTangentBasisAndLocalCoords(
    x_mm: []const f64,
    y_mm: []const f64,
    z_mm: []const f64,
    centre: [3]f64,
    local_x_out: []f64,
    local_y_out: []f64,
) ?Mat33 {
    var cov = Mat33.initZeros();
    for (0..x_mm.len) |ii| {
        const dx = x_mm[ii] - centre[0];
        const dy = y_mm[ii] - centre[1];
        const dz = z_mm[ii] - centre[2];
        cov.mat[0][0] += dx * dx;
        cov.mat[0][1] += dx * dy;
        cov.mat[0][2] += dx * dz;
        cov.mat[1][1] += dy * dy;
        cov.mat[1][2] += dy * dz;
        cov.mat[2][2] += dz * dz;
    }
    cov.mat[1][0] = cov.mat[0][1];
    cov.mat[2][0] = cov.mat[0][2];
    cov.mat[2][1] = cov.mat[1][2];

    const eig = lagomath.linsolve.eigenSymStack(3, f64, cov) catch return null;
    var normal = lagomath.initVec3(
        f64,
        eig.vectors.mat[0][0],
        eig.vectors.mat[1][0],
        eig.vectors.mat[2][0],
    );
    const norm_n = normal.normL2();
    if (!(norm_n > 0.0)) {
        return null;
    }
    normal = normal.mulScal(1.0 / norm_n);
    if (normal.get(2) < 0.0) {
        normal = normal.mulScal(-1.0);
    }

    const min_tangent_norm: f64 = 0.0017453283658983088; // sin(0.1 deg)
    var tangent_x = lagomath.initVec3(
        f64,
        1.0 - normal.get(0) * normal.get(0),
        -normal.get(1) * normal.get(0),
        -normal.get(2) * normal.get(0),
    );
    var norm_tx = tangent_x.normL2();
    if (norm_tx < min_tangent_norm) {
        tangent_x = lagomath.initVec3(
            f64,
            -normal.get(0) * normal.get(2),
            -normal.get(1) * normal.get(2),
            1.0 - normal.get(2) * normal.get(2),
        );
        norm_tx = tangent_x.normL2();
    }
    if (norm_tx < min_tangent_norm) {
        return null;
    }
    tangent_x = tangent_x.mulScal(1.0 / norm_tx);

    var tangent_y = lagomath.Vec3Ops.cross(f64, normal, tangent_x);
    const norm_ty = tangent_y.normL2();
    if (!(norm_ty > 0.0)) {
        return null;
    }
    tangent_y = tangent_y.mulScal(1.0 / norm_ty);

    var basis = Mat33.initZeros();
    for (0..3) |rr| {
        basis.mat[rr][0] = tangent_x.get(rr);
        basis.mat[rr][1] = tangent_y.get(rr);
        basis.mat[rr][2] = normal.get(rr);
    }

    for (0..x_mm.len) |ii| {
        const dx = x_mm[ii] - centre[0];
        const dy = y_mm[ii] - centre[1];
        const dz = z_mm[ii] - centre[2];
        local_x_out[ii] = dx * basis.mat[0][0] + dy * basis.mat[1][0] + dz * basis.mat[2][0];
        local_y_out[ii] = dx * basis.mat[0][1] + dy * basis.mat[1][1] + dz * basis.mat[2][1];
    }
    return basis;
}

const WorkerScratch = struct {
    wx: []f64,
    wy: []f64,
    wx_mm: []f64,
    wy_mm: []f64,
    wz_mm: []f64,
    wu: []f64,
    wv: []f64,
    ww: []f64,
    a_work: []f64,
    b_work: []f64,

    fn init(allocator: std.mem.Allocator, max_pts: usize, max_terms: usize) !WorkerScratch {
        const wx = try allocator.alloc(f64, max_pts);
        errdefer allocator.free(wx);
        const wy = try allocator.alloc(f64, max_pts);
        errdefer allocator.free(wy);
        const wx_mm = try allocator.alloc(f64, max_pts);
        errdefer allocator.free(wx_mm);
        const wy_mm = try allocator.alloc(f64, max_pts);
        errdefer allocator.free(wy_mm);
        const wz_mm = try allocator.alloc(f64, max_pts);
        errdefer allocator.free(wz_mm);
        const wu = try allocator.alloc(f64, max_pts);
        errdefer allocator.free(wu);
        const wv = try allocator.alloc(f64, max_pts);
        errdefer allocator.free(wv);
        const ww = try allocator.alloc(f64, max_pts);
        errdefer allocator.free(ww);
        const a_work = try allocator.alloc(f64, max_pts * max_terms);
        errdefer allocator.free(a_work);
        const b_work = try allocator.alloc(f64, max_pts * 3);
        errdefer allocator.free(b_work);

        return WorkerScratch{
            .wx = wx,
            .wy = wy,
            .wx_mm = wx_mm,
            .wy_mm = wy_mm,
            .wz_mm = wz_mm,
            .wu = wu,
            .wv = wv,
            .ww = ww,
            .a_work = a_work,
            .b_work = b_work,
        };
    }

    fn deinit(self: *WorkerScratch, allocator: std.mem.Allocator) void {
        allocator.free(self.wx);
        allocator.free(self.wy);
        allocator.free(self.wx_mm);
        allocator.free(self.wy_mm);
        allocator.free(self.wz_mm);
        allocator.free(self.wu);
        allocator.free(self.wv);
        allocator.free(self.ww);
        allocator.free(self.a_work);
        allocator.free(self.b_work);
    }
};

fn buildGridToColumnMap(
    allocator: std.mem.Allocator,
    ss_x: []const i32,
    ss_y: []const i32,
    nss_x: usize,
    nss_y: usize,
) StrainError![]i32 {
    const num_pts = ss_x.len;
    if (ss_y.len != num_pts) {
        return error.DimensionMismatch;
    }

    const x_sorted = try allocator.dupe(i32, ss_x);
    defer allocator.free(x_sorted);
    const y_sorted = try allocator.dupe(i32, ss_y);
    defer allocator.free(y_sorted);

    std.mem.sort(i32, x_sorted, {}, std.sort.asc(i32));
    std.mem.sort(i32, y_sorted, {}, std.sort.asc(i32));

    var ux_len: usize = 0;
    for (x_sorted) |val| {
        if (ux_len == 0 or x_sorted[ux_len - 1] != val) {
            x_sorted[ux_len] = val;
            ux_len += 1;
        }
    }
    var uy_len: usize = 0;
    for (y_sorted) |val| {
        if (uy_len == 0 or y_sorted[uy_len - 1] != val) {
            y_sorted[uy_len] = val;
            uy_len += 1;
        }
    }
    if (ux_len != nss_x or uy_len != nss_y) {
        return error.DimensionMismatch;
    }
    const x_unique = x_sorted[0..ux_len];
    const y_unique = y_sorted[0..uy_len];

    const map = try allocator.alloc(i32, nss_x * nss_y);
    errdefer allocator.free(map);
    @memset(map, -1);

    for (0..num_pts) |col| {
        const gx = lowerBoundI32(x_unique, ss_x[col]);
        const gy = lowerBoundI32(y_unique, ss_y[col]);
        const gidx = gy * nss_x + gx;
        if (map[gidx] != -1) {
            return error.DuplicateColumnCoordinate;
        }
        map[gidx] = @intCast(col);
    }
    return map;
}

fn lowerBoundI32(sorted: []const i32, target: i32) usize {
    var lo: usize = 0;
    var hi: usize = sorted.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (sorted[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn solveFrameTyped(
    comptime N: usize,
    comptime FORM: StrainForm,
    comptime USE_3D: bool,
    exec: *parachunkexec.ParaChunkExecutor,
    input: StrainInput,
    conf: StrainConfig,
    frame: usize,
    grid_map: ?[]const i32,
    input_stride: usize,
    scratches: []WorkerScratch,
    out: *StrainResults,
) !void {
    const Ctx = struct {
        input: StrainInput,
        conf: StrainConfig,
        frame: usize,
        grid_map: ?[]const i32,
        input_stride: usize,
        scratches: []WorkerScratch,
        out: *StrainResults,

        fn run(ctx_ptr: *anyopaque, worker_idx: usize, start_sw: usize, end_sw: usize) void {
            const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const scratch = &ctx.scratches[worker_idx];
            const nss_x = ctx.input.nss_x;
            const nss_y = ctx.input.nss_y;
            const sw_size = ctx.conf.window_size;
            const swr: isize = @intCast(sw_size / 2);
            const min_pts: usize = @intFromFloat(
                @ceil(ctx.conf.partial_window * @as(f64, @floatFromInt(sw_size * sw_size))),
            );
            const frame_in_off = ctx.frame * ctx.input_stride;
            const frame_out_off = ctx.frame * ctx.out.nwindows;

            for (start_sw..end_sw) |sw| {
                const centre_col_i: i32 = if (ctx.grid_map) |m| m[sw] else @intCast(sw);
                if (centre_col_i < 0) {
                    continue;
                }
                const centre_col: usize = @intCast(centre_col_i);
                const out_idx = frame_out_off + sw;
                const in_centre = frame_in_off + centre_col;

                const x0 = ctx.input.ss_x[centre_col];
                const y0 = ctx.input.ss_y[centre_col];
                ctx.out.x[out_idx] = x0;
                ctx.out.y[out_idx] = y0;
                if (ctx.input.x_mm) |xm| ctx.out.x_mm[out_idx] = xm[in_centre];
                if (ctx.input.y_mm) |ym| ctx.out.y_mm[out_idx] = ym[in_centre];
                if (ctx.input.z_mm) |zm| ctx.out.z_mm[out_idx] = zm[in_centre];

                if (USE_3D) {
                    const xm = ctx.input.x_mm.?;
                    const ym = ctx.input.y_mm.?;
                    const zm = ctx.input.z_mm.?;
                    if (!std.math.isFinite(xm[in_centre]) or
                        !std.math.isFinite(ym[in_centre]) or
                        !std.math.isFinite(zm[in_centre]))
                    {
                        continue;
                    }
                }

                const x0_idx: isize = @intCast(sw % nss_x);
                const y0_idx: isize = @intCast(sw / nss_x);
                const max_x_i: isize = @intCast(nss_x - 1);
                const max_y_i: isize = @intCast(nss_y - 1);
                const min_x: usize = @intCast(@max(@as(isize, 0), x0_idx - swr));
                const max_x: usize = @intCast(@min(max_x_i, x0_idx + swr));
                const min_y: usize = @intCast(@max(@as(isize, 0), y0_idx - swr));
                const max_y: usize = @intCast(@min(max_y_i, y0_idx + swr));

                var widx: usize = 0;
                for (min_y..(max_y + 1)) |jj| {
                    for (min_x..(max_x + 1)) |ii| {
                        const idx_2d = jj * nss_x + ii;
                        const col_i: i32 = if (ctx.grid_map) |m|
                            m[idx_2d]
                        else
                            @intCast(idx_2d);
                        if (col_i < 0) {
                            continue;
                        }
                        const col: usize = @intCast(col_i);
                        const idx_3d = frame_in_off + col;
                        const u_val = ctx.input.u[idx_3d];
                        const v_val = ctx.input.v[idx_3d];
                        const w_val = if (ctx.input.w) |wa| wa[idx_3d] else 0.0;
                        if (!std.math.isFinite(u_val) or
                            !std.math.isFinite(v_val) or
                            !std.math.isFinite(w_val))
                        {
                            continue;
                        }

                        if (USE_3D) {
                            const xm = ctx.input.x_mm.?[idx_3d];
                            const ym = ctx.input.y_mm.?[idx_3d];
                            const zm = ctx.input.z_mm.?[idx_3d];
                            if (!std.math.isFinite(xm) or
                                !std.math.isFinite(ym) or
                                !std.math.isFinite(zm))
                            {
                                continue;
                            }
                            scratch.wx_mm[widx] = xm - u_val;
                            scratch.wy_mm[widx] = ym - v_val;
                            scratch.wz_mm[widx] = zm - w_val;
                        } else {
                            scratch.wx[widx] = @floatFromInt(ctx.input.ss_x[col] - x0);
                            scratch.wy[widx] = @floatFromInt(ctx.input.ss_y[col] - y0);
                        }
                        scratch.wu[widx] = u_val;
                        scratch.wv[widx] = v_val;
                        scratch.ww[widx] = w_val;
                        widx += 1;
                    }
                }

                if (widx < min_pts) {
                    continue;
                }

                var basis = mat33Identity();
                if (USE_3D) {
                    const u_c = ctx.input.u[in_centre];
                    const v_c = ctx.input.v[in_centre];
                    const w_c = if (ctx.input.w) |wa| wa[in_centre] else 0.0;
                    const centre = [3]f64{
                        ctx.input.x_mm.?[in_centre] - u_c,
                        ctx.input.y_mm.?[in_centre] - v_c,
                        ctx.input.z_mm.?[in_centre] - w_c,
                    };
                    basis = computeTangentBasisAndLocalCoords(
                        scratch.wx_mm[0..widx],
                        scratch.wy_mm[0..widx],
                        scratch.wz_mm[0..widx],
                        centre,
                        scratch.wx[0..widx],
                        scratch.wy[0..widx],
                    ) orelse continue;
                }

                var coeffs = lagomath.Mat(N, 3, f64).initZeros();
                const fit_ok = smooth.fitDisplacements(
                    N,
                    scratch.wx[0..widx],
                    scratch.wy[0..widx],
                    scratch.wu[0..widx],
                    scratch.wv[0..widx],
                    scratch.ww[0..widx],
                    scratch.a_work,
                    scratch.b_work,
                    &coeffs,
                );
                if (!fit_ok) {
                    continue;
                }

                // At local centre (0, 0), gradient of Q4/Q9 is simply (c[1], c[2]).
                var def_grad = Mat33.initZeros();
                if (USE_3D) {
                    var grad_mat = Mat33.initZeros();
                    grad_mat.mat[0][0] = coeffs.mat[1][0];
                    grad_mat.mat[0][1] = coeffs.mat[2][0];
                    grad_mat.mat[1][0] = coeffs.mat[1][1];
                    grad_mat.mat[1][1] = coeffs.mat[2][1];
                    grad_mat.mat[2][0] = coeffs.mat[1][2];
                    grad_mat.mat[2][1] = coeffs.mat[2][2];
                    def_grad = mat33MulTransposeLeft(basis, grad_mat);
                    def_grad.mat[0][0] += 1.0;
                    def_grad.mat[1][1] += 1.0;
                    def_grad.mat[2][2] += 1.0;
                } else {
                    def_grad.mat[0][0] = 1.0 + coeffs.mat[1][0];
                    def_grad.mat[0][1] = coeffs.mat[2][0];
                    def_grad.mat[1][0] = coeffs.mat[1][1];
                    def_grad.mat[1][1] = 1.0 + coeffs.mat[2][1];
                    def_grad.mat[2][0] = coeffs.mat[1][2];
                    def_grad.mat[2][1] = coeffs.mat[2][2];
                    def_grad.mat[2][2] = 1.0;
                }

                const eps = computeStrainTensor(FORM, def_grad) orelse continue;
                if (!mat33IsFinite(def_grad) or !mat33IsFinite(eps)) {
                    continue;
                }

                var in_plane = Mat22.initZeros();
                in_plane.mat[0][0] = eps.mat[0][0];
                in_plane.mat[0][1] = eps.mat[0][1];
                in_plane.mat[1][0] = eps.mat[1][0];
                in_plane.mat[1][1] = eps.mat[1][1];
                const p_vals = lagomath.linsolve.eigenValuesSymStack(2, f64, in_plane) catch
                    continue;

                ctx.out.def_grad[out_idx * 6 + 0] = def_grad.mat[0][0];
                ctx.out.def_grad[out_idx * 6 + 1] = def_grad.mat[0][1];
                ctx.out.def_grad[out_idx * 6 + 2] = def_grad.mat[1][0];
                ctx.out.def_grad[out_idx * 6 + 3] = def_grad.mat[1][1];
                ctx.out.def_grad[out_idx * 6 + 4] = def_grad.mat[2][0];
                ctx.out.def_grad[out_idx * 6 + 5] = def_grad.mat[2][1];

                ctx.out.strain[out_idx * 4 + 0] = eps.mat[0][0];
                ctx.out.strain[out_idx * 4 + 1] = eps.mat[0][1];
                ctx.out.strain[out_idx * 4 + 2] = eps.mat[1][0];
                ctx.out.strain[out_idx * 4 + 3] = eps.mat[1][1];

                // Principal strains stored descending: eps1 >= eps2
                ctx.out.principal_strain[out_idx * 2 + 0] = p_vals.get(1);
                ctx.out.principal_strain[out_idx * 2 + 1] = p_vals.get(0);
                ctx.out.valid_window[out_idx] = 1;
            }
        }
    };

    var ctx = Ctx{
        .input = input,
        .conf = conf,
        .frame = frame,
        .grid_map = grid_map,
        .input_stride = input_stride,
        .scratches = scratches,
        .out = out,
    };
    try exec.runStaticRange(&ctx, Ctx.run, out.nwindows);
}

fn dispatchFrame(
    comptime N: usize,
    comptime USE_3D: bool,
    exec: *parachunkexec.ParaChunkExecutor,
    input: StrainInput,
    conf: StrainConfig,
    frame: usize,
    grid_map: ?[]const i32,
    input_stride: usize,
    scratches: []WorkerScratch,
    out: *StrainResults,
) !void {
    switch (conf.form) {
        .green => try solveFrameTyped(
            N,
            .green,
            USE_3D,
            exec,
            input,
            conf,
            frame,
            grid_map,
            input_stride,
            scratches,
            out,
        ),
        .almansi => try solveFrameTyped(
            N,
            .almansi,
            USE_3D,
            exec,
            input,
            conf,
            frame,
            grid_map,
            input_stride,
            scratches,
            out,
        ),
        .hencky => try solveFrameTyped(
            N,
            .hencky,
            USE_3D,
            exec,
            input,
            conf,
            frame,
            grid_map,
            input_stride,
            scratches,
            out,
        ),
        .biot_euler => try solveFrameTyped(
            N,
            .biot_euler,
            USE_3D,
            exec,
            input,
            conf,
            frame,
            grid_map,
            input_stride,
            scratches,
            out,
        ),
        .biot_lagrange => try solveFrameTyped(
            N,
            .biot_lagrange,
            USE_3D,
            exec,
            input,
            conf,
            frame,
            grid_map,
            input_stride,
            scratches,
            out,
        ),
    }
}

pub fn calculateStrain(
    allocator: std.mem.Allocator,
    io: std.Io,
    input: StrainInput,
    conf: StrainConfig,
) !StrainResults {
    try validateStrainConfig(conf);
    const nwindows = input.nss_x * input.nss_y;
    const input_stride = if (input.compact_input) input.ss_x.len else nwindows;
    if (input.ss_x.len != input_stride or input.ss_y.len != input_stride) {
        return error.DimensionMismatch;
    }
    if (input.u.len != input.num_frames * input_stride or
        input.v.len != input.num_frames * input_stride)
    {
        return error.DimensionMismatch;
    }
    if (input.use_3d_coordinates) {
        if (input.x_mm == null or input.y_mm == null or input.z_mm == null) {
            return error.DimensionMismatch;
        }
    }

    var grid_map: ?[]i32 = null;
    defer if (grid_map) |m| allocator.free(m);
    if (input.compact_input) {
        grid_map = try buildGridToColumnMap(
            allocator,
            input.ss_x,
            input.ss_y,
            input.nss_x,
            input.nss_y,
        );
    }

    const worker_budget = scalingpolicy.resolveWorkerBudget(conf.num_threads);
    var pool = scalingpolicy.ManagedThreadPool.init(allocator, worker_budget);
    defer pool.deinit();
    var exec = pool.executor();

    const max_pts = conf.window_size * conf.window_size;
    const max_terms = conf.poly_order.numTerms();
    const scratches = try allocator.alloc(WorkerScratch, exec.workers_num);
    defer allocator.free(scratches);
    var init_count: usize = 0;
    errdefer {
        for (0..init_count) |ww| {
            scratches[ww].deinit(allocator);
        }
    }
    for (0..exec.workers_num) |ww| {
        scratches[ww] = try WorkerScratch.init(allocator, max_pts, max_terms);
        init_count += 1;
    }
    defer {
        for (0..exec.workers_num) |ww| {
            scratches[ww].deinit(allocator);
        }
    }

    var out = try StrainResults.init(allocator, input.num_frames, input.nss_x, input.nss_y);
    errdefer out.deinit(allocator);

    for (0..input.num_frames) |frame| {
        if (input.use_3d_coordinates) {
            switch (conf.poly_order) {
                .q4 => try dispatchFrame(
                    4,
                    true,
                    &exec,
                    input,
                    conf,
                    frame,
                    grid_map,
                    input_stride,
                    scratches,
                    &out,
                ),
                .q9 => try dispatchFrame(
                    9,
                    true,
                    &exec,
                    input,
                    conf,
                    frame,
                    grid_map,
                    input_stride,
                    scratches,
                    &out,
                ),
            }
        } else {
            switch (conf.poly_order) {
                .q4 => try dispatchFrame(
                    4,
                    false,
                    &exec,
                    input,
                    conf,
                    frame,
                    grid_map,
                    input_stride,
                    scratches,
                    &out,
                ),
                .q9 => try dispatchFrame(
                    9,
                    false,
                    &exec,
                    input,
                    conf,
                    frame,
                    grid_map,
                    input_stride,
                    scratches,
                    &out,
                ),
            }
        }

        if (conf.save.output_results) {
            const fname = if (frame < input.filenames.len)
                try allocator.dupe(u8, input.filenames[frame])
            else
                try std.fmt.allocPrint(allocator, "frame_{d:0>4}", .{frame});
            defer allocator.free(fname);
            try out.writeFrameToDisk(allocator, io, frame, conf.save, fname);
        }
    }

    return out;
}

/// Convenience helper: computes 2D strain directly from in-memory `DicResults`.
pub fn calculateStrain2dFromDic(
    allocator: std.mem.Allocator,
    io: std.Io,
    dic_res: *const results_mod.DicResults,
    conf: StrainConfig,
    filenames: []const []const u8,
) !StrainResults {
    // Count unique x and y coordinates in compact DicResults
    const x_sorted = try allocator.dupe(i32, dic_res.ss_x);
    defer allocator.free(x_sorted);
    const y_sorted = try allocator.dupe(i32, dic_res.ss_y);
    defer allocator.free(y_sorted);
    std.mem.sort(i32, x_sorted, {}, std.sort.asc(i32));
    std.mem.sort(i32, y_sorted, {}, std.sort.asc(i32));

    var ux: usize = 0;
    for (x_sorted) |val| {
        if (ux == 0 or x_sorted[ux - 1] != val) {
            x_sorted[ux] = val;
            ux += 1;
        }
    }
    var uy: usize = 0;
    for (y_sorted) |val| {
        if (uy == 0 or y_sorted[uy - 1] != val) {
            y_sorted[uy] = val;
            uy += 1;
        }
    }

    return calculateStrain(allocator, io, .{
        .nss_x = ux,
        .nss_y = uy,
        .num_frames = dic_res.num_frames,
        .ss_x = dic_res.ss_x,
        .ss_y = dic_res.ss_y,
        .u = dic_res.u,
        .v = dic_res.v,
        .compact_input = true,
        .use_3d_coordinates = false,
        .filenames = filenames,
    }, conf);
}

/// Convenience helper: computes 3D surface strain directly from stereo `DicResults`.
pub fn calculateStrain3dFromDic(
    allocator: std.mem.Allocator,
    io: std.Io,
    dic_res: *const results_mod.DicResults,
    conf: StrainConfig,
    filenames: []const []const u8,
) !StrainResults {
    if (!dic_res.stereo) {
        return error.DimensionMismatch;
    }
    const x_sorted = try allocator.dupe(i32, dic_res.ss_x);
    defer allocator.free(x_sorted);
    const y_sorted = try allocator.dupe(i32, dic_res.ss_y);
    defer allocator.free(y_sorted);
    std.mem.sort(i32, x_sorted, {}, std.sort.asc(i32));
    std.mem.sort(i32, y_sorted, {}, std.sort.asc(i32));

    var ux: usize = 0;
    for (x_sorted) |val| {
        if (ux == 0 or x_sorted[ux - 1] != val) {
            x_sorted[ux] = val;
            ux += 1;
        }
    }
    var uy: usize = 0;
    for (y_sorted) |val| {
        if (uy == 0 or y_sorted[uy - 1] != val) {
            y_sorted[uy] = val;
            uy += 1;
        }
    }

    return calculateStrain(allocator, io, .{
        .nss_x = ux,
        .nss_y = uy,
        .num_frames = dic_res.num_frames,
        .ss_x = dic_res.ss_x,
        .ss_y = dic_res.ss_y,
        .x_mm = dic_res.x_mm,
        .y_mm = dic_res.y_mm,
        .z_mm = dic_res.z_mm,
        .u = dic_res.u_mm.?,
        .v = dic_res.v_mm.?,
        .w = dic_res.w_mm,
        .compact_input = true,
        .use_3d_coordinates = true,
        .filenames = filenames,
    }, conf);
}
