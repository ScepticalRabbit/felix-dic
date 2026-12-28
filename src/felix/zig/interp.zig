// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const config = @import("config.zig");
const image_mod = @import("image.zig");
const parachunkexec = @import("parachunkexec.zig");

pub fn InterpVals(comptime T: type) type {
    return struct {
        f: T,
        dfdx: T,
        dfdy: T,
    };
}

pub fn Bspline(comptime T: type) type {
    return struct {
        const Self = @This();

        px_hori: usize,
        px_vert: usize,
        padded_hori: usize,
        padded_vert: usize,
        coeff_padded: []T,

        pub fn init(
            allocator: std.mem.Allocator,
            exec: ?*parachunkexec.ParaChunkExecutor,
            img: image_mod.Image,
        ) !Self {
            const px_hori = img.width;
            const px_vert = img.height;
            const padded_hori = px_hori + 4;
            const padded_vert = px_vert + 4;
            const coeff_padded = try allocator.alloc(T, padded_hori * padded_vert);
            errdefer allocator.free(coeff_padded);

            var self = Self{
                .px_hori = px_hori,
                .px_vert = px_vert,
                .padded_hori = padded_hori,
                .padded_vert = padded_vert,
                .coeff_padded = coeff_padded,
            };

            const CopyCtx = struct {
                bspline: *Self,
                img: image_mod.Image,

                fn run(ctx_ptr: *anyopaque, _: usize, start_y: usize, end_y: usize) void {
                    const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
                    const max_x: isize = @intCast(ctx.bspline.px_hori - 1);
                    const max_y: isize = @intCast(ctx.bspline.px_vert - 1);
                    const stride = ctx.bspline.padded_hori;
                    for (start_y..end_y) |yy| {
                        const src_y: usize = @intCast(
                            std.math.clamp(@as(isize, @intCast(yy)) - 2, 0, max_y),
                        );
                        const dst_row = yy * stride;
                        for (0..stride) |xx| {
                            const src_x: usize = @intCast(
                                std.math.clamp(@as(isize, @intCast(xx)) - 2, 0, max_x),
                            );
                            const px_val = image_mod.getPixelF64(ctx.img, src_x, src_y);
                            ctx.bspline.coeff_padded[dst_row + xx] = @floatCast(px_val);
                        }
                    }
                }
            };

            var copy_ctx = CopyCtx{ .bspline = &self, .img = img };
            if (exec) |ex| {
                ex.runStaticRange(&copy_ctx, CopyCtx.run, padded_vert) catch unreachable;
            } else {
                CopyCtx.run(&copy_ctx, 0, 0, padded_vert);
            }

            self.prefilterX(exec);
            self.prefilterY(exec);
            return self;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.coeff_padded);
            self.px_hori = 0;
            self.px_vert = 0;
        }

        inline fn basis(t_val: T) [4]T {
            const tt = t_val * t_val;
            const ttt = tt * t_val;
            return .{
                (1.0 - 3.0 * t_val + 3.0 * tt - ttt) / 6.0,
                (4.0 - 6.0 * tt + 3.0 * ttt) / 6.0,
                (1.0 + 3.0 * t_val + 3.0 * tt - 3.0 * ttt) / 6.0,
                ttt / 6.0,
            };
        }

        inline fn basisDeriv(t_val: T) [4]T {
            const tt = t_val * t_val;
            return .{
                (-3.0 + 6.0 * t_val - 3.0 * tt) / 6.0,
                (-12.0 * t_val + 9.0 * tt) / 6.0,
                (3.0 + 6.0 * t_val - 9.0 * tt) / 6.0,
                (3.0 * tt) / 6.0,
            };
        }

        fn prefilterX(self: *Self, exec: ?*parachunkexec.ParaChunkExecutor) void {
            const Ctx = struct {
                bspline: *Self,

                fn run(ctx_ptr: *anyopaque, _: usize, start_y: usize, end_y: usize) void {
                    const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
                    const pole: T = @sqrt(@as(T, 3.0)) - 2.0;
                    const lambda: T = (1.0 - pole) * (1.0 - 1.0 / pole);
                    const end_scale: T = pole / (pole * pole - 1.0);
                    const stride = ctx.bspline.padded_hori;

                    for (start_y..end_y) |yy| {
                        const row = ctx.bspline.coeff_padded[yy * stride .. (yy + 1) * stride];
                        for (row) |*val| {
                            val.* *= lambda;
                        }
                        for (1..stride) |xx| {
                            row[xx] += pole * row[xx - 1];
                        }
                        row[stride - 1] = end_scale * row[stride - 1];
                        var xx: usize = stride - 2;
                        while (true) : (xx -= 1) {
                            row[xx] = pole * (row[xx + 1] - row[xx]);
                            if (xx == 0) break;
                        }
                    }
                }
            };

            var ctx = Ctx{ .bspline = self };
            if (exec) |ex| {
                ex.runStaticRange(&ctx, Ctx.run, self.padded_vert) catch unreachable;
            } else {
                Ctx.run(&ctx, 0, 0, self.padded_vert);
            }
        }

        fn prefilterY(self: *Self, exec: ?*parachunkexec.ParaChunkExecutor) void {
            const Ctx = struct {
                bspline: *Self,

                fn run(ctx_ptr: *anyopaque, _: usize, start_x: usize, end_x: usize) void {
                    const ctx: *@This() = @ptrCast(@alignCast(ctx_ptr));
                    const pole: T = @sqrt(@as(T, 3.0)) - 2.0;
                    const lambda: T = (1.0 - pole) * (1.0 - 1.0 / pole);
                    const end_scale: T = pole / (pole * pole - 1.0);
                    const stride = ctx.bspline.padded_hori;
                    const height = ctx.bspline.padded_vert;

                    for (0..height) |yy| {
                        const row = ctx.bspline.coeff_padded[yy * stride ..];
                        for (start_x..end_x) |xx| {
                            row[xx] *= lambda;
                        }
                    }
                    for (1..height) |yy| {
                        const curr = ctx.bspline.coeff_padded[yy * stride ..];
                        const prev = ctx.bspline.coeff_padded[(yy - 1) * stride ..];
                        for (start_x..end_x) |xx| {
                            curr[xx] += pole * prev[xx];
                        }
                    }
                    const last_row = ctx.bspline.coeff_padded[(height - 1) * stride ..];
                    for (start_x..end_x) |xx| {
                        last_row[xx] = end_scale * last_row[xx];
                    }
                    var yy: usize = height - 2;
                    while (true) : (yy -= 1) {
                        const curr = ctx.bspline.coeff_padded[yy * stride ..];
                        const next = ctx.bspline.coeff_padded[(yy + 1) * stride ..];
                        for (start_x..end_x) |xx| {
                            curr[xx] = pole * (next[xx] - curr[xx]);
                        }
                        if (yy == 0) break;
                    }
                }
            };

            var ctx = Ctx{ .bspline = self };
            if (exec) |ex| {
                ex.runStaticRange(&ctx, Ctx.run, self.padded_hori) catch unreachable;
            } else {
                Ctx.run(&ctx, 0, 0, self.padded_hori);
            }
        }

        pub fn eval(self: *const Self, subpx_x: T, subpx_y: T) T {
            const max_x: T = @floatFromInt(self.px_hori - 1);
            const max_y: T = @floatFromInt(self.px_vert - 1);
            const clamped_x = std.math.clamp(subpx_x, 0.0, max_x);
            const clamped_y = std.math.clamp(subpx_y, 0.0, max_y);

            const ix_base: usize = @intFromFloat(clamped_x);
            const iy_base: usize = @intFromFloat(clamped_y);
            const ix = ix_base + 2;
            const iy = iy_base + 2;
            const tx = clamped_x - @as(T, @floatFromInt(ix_base));
            const ty = clamped_y - @as(T, @floatFromInt(iy_base));

            const bx = basis(tx);
            const by = basis(ty);
            const stride = self.padded_hori;

            const r0 = self.coeff_padded[(iy - 1) * stride ..];
            const r1 = self.coeff_padded[iy * stride ..];
            const r2 = self.coeff_padded[(iy + 1) * stride ..];
            const r3 = self.coeff_padded[(iy + 2) * stride ..];

            const xx0 = ix - 1;
            const xx1 = ix;
            const xx2 = ix + 1;
            const xx3 = ix + 2;

            const sum0 = r0[xx0] * bx[0] + r0[xx1] * bx[1] +
                r0[xx2] * bx[2] + r0[xx3] * bx[3];
            const sum1 = r1[xx0] * bx[0] + r1[xx1] * bx[1] +
                r1[xx2] * bx[2] + r1[xx3] * bx[3];
            const sum2 = r2[xx0] * bx[0] + r2[xx1] * bx[1] +
                r2[xx2] * bx[2] + r2[xx3] * bx[3];
            const sum3 = r3[xx0] * bx[0] + r3[xx1] * bx[1] +
                r3[xx2] * bx[2] + r3[xx3] * bx[3];

            return sum0 * by[0] + sum1 * by[1] + sum2 * by[2] + sum3 * by[3];
        }

        pub fn evalDx(self: *const Self, subpx_x: T, subpx_y: T) T {
            const max_x: T = @floatFromInt(self.px_hori - 1);
            const max_y: T = @floatFromInt(self.px_vert - 1);
            const clamped_x = std.math.clamp(subpx_x, 0.0, max_x);
            const clamped_y = std.math.clamp(subpx_y, 0.0, max_y);

            const ix_base: usize = @intFromFloat(clamped_x);
            const iy_base: usize = @intFromFloat(clamped_y);
            const ix = ix_base + 2;
            const iy = iy_base + 2;
            const tx = clamped_x - @as(T, @floatFromInt(ix_base));
            const ty = clamped_y - @as(T, @floatFromInt(iy_base));

            const dbx = basisDeriv(tx);
            const by = basis(ty);
            const stride = self.padded_hori;

            var dfdx: T = 0.0;
            for (0..4) |jj| {
                const row = self.coeff_padded[(iy + jj - 1) * stride ..];
                const row_sum = row[ix - 1] * dbx[0] + row[ix] * dbx[1] +
                    row[ix + 1] * dbx[2] + row[ix + 2] * dbx[3];
                dfdx += row_sum * by[jj];
            }
            return dfdx;
        }

        pub fn evalDy(self: *const Self, subpx_x: T, subpx_y: T) T {
            const max_x: T = @floatFromInt(self.px_hori - 1);
            const max_y: T = @floatFromInt(self.px_vert - 1);
            const clamped_x = std.math.clamp(subpx_x, 0.0, max_x);
            const clamped_y = std.math.clamp(subpx_y, 0.0, max_y);

            const ix_base: usize = @intFromFloat(clamped_x);
            const iy_base: usize = @intFromFloat(clamped_y);
            const ix = ix_base + 2;
            const iy = iy_base + 2;
            const tx = clamped_x - @as(T, @floatFromInt(ix_base));
            const ty = clamped_y - @as(T, @floatFromInt(iy_base));

            const bx = basis(tx);
            const dby = basisDeriv(ty);
            const stride = self.padded_hori;

            var dfdy: T = 0.0;
            for (0..4) |jj| {
                const row = self.coeff_padded[(iy + jj - 1) * stride ..];
                const row_sum = row[ix - 1] * bx[0] + row[ix] * bx[1] +
                    row[ix + 1] * bx[2] + row[ix + 2] * bx[3];
                dfdy += row_sum * dby[jj];
            }
            return dfdy;
        }

        pub fn evalAndDerivs(self: *const Self, subpx_x: T, subpx_y: T) InterpVals(T) {
            const max_x: T = @floatFromInt(self.px_hori - 1);
            const max_y: T = @floatFromInt(self.px_vert - 1);
            const clamped_x = std.math.clamp(subpx_x, 0.0, max_x);
            const clamped_y = std.math.clamp(subpx_y, 0.0, max_y);

            const ix_base: usize = @intFromFloat(clamped_x);
            const iy_base: usize = @intFromFloat(clamped_y);
            const ix = ix_base + 2;
            const iy = iy_base + 2;
            const tx = clamped_x - @as(T, @floatFromInt(ix_base));
            const ty = clamped_y - @as(T, @floatFromInt(iy_base));

            const bx = basis(tx);
            const by = basis(ty);
            const dbx = basisDeriv(tx);
            const dby = basisDeriv(ty);
            const stride = self.padded_hori;

            const r0 = self.coeff_padded[(iy - 1) * stride ..];
            const r1 = self.coeff_padded[iy * stride ..];
            const r2 = self.coeff_padded[(iy + 1) * stride ..];
            const r3 = self.coeff_padded[(iy + 2) * stride ..];

            const xx0 = ix - 1;
            const xx1 = ix;
            const xx2 = ix + 1;
            const xx3 = ix + 2;

            const sum_f0 = r0[xx0] * bx[0] + r0[xx1] * bx[1] +
                r0[xx2] * bx[2] + r0[xx3] * bx[3];
            const sum_f1 = r1[xx0] * bx[0] + r1[xx1] * bx[1] +
                r1[xx2] * bx[2] + r1[xx3] * bx[3];
            const sum_f2 = r2[xx0] * bx[0] + r2[xx1] * bx[1] +
                r2[xx2] * bx[2] + r2[xx3] * bx[3];
            const sum_f3 = r3[xx0] * bx[0] + r3[xx1] * bx[1] +
                r3[xx2] * bx[2] + r3[xx3] * bx[3];

            const sum_dx0 = r0[xx0] * dbx[0] + r0[xx1] * dbx[1] +
                r0[xx2] * dbx[2] + r0[xx3] * dbx[3];
            const sum_dx1 = r1[xx0] * dbx[0] + r1[xx1] * dbx[1] +
                r1[xx2] * dbx[2] + r1[xx3] * dbx[3];
            const sum_dx2 = r2[xx0] * dbx[0] + r2[xx1] * dbx[1] +
                r2[xx2] * dbx[2] + r2[xx3] * dbx[3];
            const sum_dx3 = r3[xx0] * dbx[0] + r3[xx1] * dbx[1] +
                r3[xx2] * dbx[2] + r3[xx3] * dbx[3];

            return InterpVals(T){
                .f = sum_f0 * by[0] + sum_f1 * by[1] +
                    sum_f2 * by[2] + sum_f3 * by[3],
                .dfdx = sum_dx0 * by[0] + sum_dx1 * by[1] +
                    sum_dx2 * by[2] + sum_dx3 * by[3],
                .dfdy = sum_f0 * dby[0] + sum_f1 * dby[1] +
                    sum_f2 * dby[2] + sum_f3 * dby[3],
            };
        }
    };
}

pub fn Hermite(comptime T: type) type {
    return struct {
        const Self = @This();

        px_hori: usize,
        px_vert: usize,
        image: []T,
        dx: []T,
        dy: []T,
        dxy: []T,

        pub fn init(allocator: std.mem.Allocator, img: image_mod.Image) !Self {
            const px_hori = img.width;
            const px_vert = img.height;
            const num_px = px_hori * px_vert;

            const image = try allocator.alloc(T, num_px);
            errdefer allocator.free(image);
            const dx = try allocator.alloc(T, num_px);
            errdefer allocator.free(dx);
            const dy = try allocator.alloc(T, num_px);
            errdefer allocator.free(dy);
            const dxy = try allocator.alloc(T, num_px);
            errdefer allocator.free(dxy);

            for (0..px_vert) |yy| {
                for (0..px_hori) |xx| {
                    image[yy * px_hori + xx] = @floatCast(
                        image_mod.getPixelF64(img, xx, yy),
                    );
                }
            }

            const max_dim = @max(px_hori, px_vert);
            const line = try allocator.alloc(T, max_dim);
            defer allocator.free(line);
            const tridiag = try allocator.alloc(T, max_dim);
            defer allocator.free(tridiag);
            const work = try allocator.alloc(T, max_dim * 5);
            defer allocator.free(work);

            // Compute dx along rows
            for (0..px_vert) |yy| {
                const row_off = yy * px_hori;
                @memcpy(line[0..px_hori], image[row_off .. row_off + px_hori]);
                @memset(tridiag[0..px_hori], 0.0);
                csplineInitUnit(line[0..px_hori], tridiag[0..px_hori], work);
                for (0..px_hori) |xx| {
                    dx[row_off + xx] = csplineDerivAtGrid(
                        line[0..px_hori],
                        tridiag[0..px_hori],
                        xx,
                    );
                }
            }

            // Compute dy along columns
            for (0..px_hori) |xx| {
                for (0..px_vert) |yy| {
                    line[yy] = image[yy * px_hori + xx];
                }
                @memset(tridiag[0..px_vert], 0.0);
                csplineInitUnit(line[0..px_vert], tridiag[0..px_vert], work);
                for (0..px_vert) |yy| {
                    dy[yy * px_hori + xx] = csplineDerivAtGrid(
                        line[0..px_vert],
                        tridiag[0..px_vert],
                        yy,
                    );
                }
            }

            // Compute dxy along rows of dy
            for (0..px_vert) |yy| {
                const row_off = yy * px_hori;
                @memcpy(line[0..px_hori], dy[row_off .. row_off + px_hori]);
                @memset(tridiag[0..px_hori], 0.0);
                csplineInitUnit(line[0..px_hori], tridiag[0..px_hori], work);
                for (0..px_hori) |xx| {
                    dxy[row_off + xx] = csplineDerivAtGrid(
                        line[0..px_hori],
                        tridiag[0..px_hori],
                        xx,
                    );
                }
            }

            return Self{
                .px_hori = px_hori,
                .px_vert = px_vert,
                .image = image,
                .dx = dx,
                .dy = dy,
                .dxy = dxy,
            };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.image);
            allocator.free(self.dx);
            allocator.free(self.dy);
            allocator.free(self.dxy);
            self.px_hori = 0;
            self.px_vert = 0;
        }

        fn csplineInitUnit(data: []const T, tridiag_sol: []T, work: []T) void {
            const num_points = data.len;
            if (num_points < 3) {
                return;
            }
            const sys_size = num_points - 2;
            const rhs = work[0..sys_size];
            const gamma = work[sys_size .. 2 * sys_size];
            const alpha = work[2 * sys_size .. 3 * sys_size];
            const coeff_c = work[3 * sys_size .. 4 * sys_size];
            const z_vec = work[4 * sys_size .. 5 * sys_size];

            for (0..sys_size) |ii| {
                const ydiff_i = data[ii + 1] - data[ii];
                const ydiff_ip1 = data[ii + 2] - data[ii + 1];
                rhs[ii] = 3.0 * (ydiff_ip1 - ydiff_i);
            }

            alpha[0] = 4.0;
            gamma[0] = 1.0 / alpha[0];
            for (1..(sys_size - 1)) |ii| {
                alpha[ii] = 4.0 - gamma[ii - 1];
                gamma[ii] = 1.0 / alpha[ii];
            }
            if (sys_size > 1) {
                alpha[sys_size - 1] = 4.0 - gamma[sys_size - 2];
            }

            z_vec[0] = rhs[0];
            for (1..sys_size) |ii| {
                z_vec[ii] = rhs[ii] - gamma[ii - 1] * z_vec[ii - 1];
            }
            for (0..sys_size) |ii| {
                coeff_c[ii] = z_vec[ii] / alpha[ii];
            }

            tridiag_sol[sys_size] = coeff_c[sys_size - 1];
            if (sys_size >= 2) {
                var ii: usize = sys_size - 2;
                while (true) : (ii -= 1) {
                    tridiag_sol[ii + 1] = coeff_c[ii] - gamma[ii] * tridiag_sol[ii + 2];
                    if (ii == 0) break;
                }
            }
        }

        fn csplineDerivAtGrid(data: []const T, tridiag_sol: []const T, idx: usize) T {
            if (idx + 1 >= data.len) {
                return 0.0;
            }
            const dy_val = data[idx + 1] - data[idx];
            const s_i = tridiag_sol[idx];
            const s_ip1 = tridiag_sol[idx + 1];
            return dy_val - (s_ip1 + 2.0 * s_i) / 3.0;
        }

        inline fn lookupCell(self: *const Self, subpx_x: T, subpx_y: T) struct {
            xi: usize,
            yi: usize,
        } {
            const max_xi: T = @floatFromInt(self.px_hori - 2);
            const max_yi: T = @floatFromInt(self.px_vert - 2);
            const xi: usize = if (subpx_x < 0.0)
                0
            else if (subpx_x > max_xi)
                self.px_hori - 2
            else
                @intFromFloat(subpx_x);
            const yi: usize = if (subpx_y < 0.0)
                0
            else if (subpx_y > max_yi)
                self.px_vert - 2
            else
                @intFromFloat(subpx_y);
            return .{ .xi = xi, .yi = yi };
        }

        pub fn evalAndDerivs(self: *const Self, subpx_x: T, subpx_y: T) InterpVals(T) {
            const cell = self.lookupCell(subpx_x, subpx_y);
            const xi = cell.xi;
            const yi = cell.yi;
            const stride = self.px_hori;

            const idx00 = yi * stride + xi;
            const idx01 = (yi + 1) * stride + xi;
            const idx10 = yi * stride + (xi + 1);
            const idx11 = (yi + 1) * stride + (xi + 1);

            const d00 = self.image[idx00];
            const d01 = self.image[idx01];
            const d10 = self.image[idx10];
            const d11 = self.image[idx11];

            const dx00 = self.dx[idx00];
            const dx01 = self.dx[idx01];
            const dx10 = self.dx[idx10];
            const dx11 = self.dx[idx11];

            const dy00 = self.dy[idx00];
            const dy01 = self.dy[idx01];
            const dy10 = self.dy[idx10];
            const dy11 = self.dy[idx11];

            const dxy00 = self.dxy[idx00];
            const dxy01 = self.dxy[idx01];
            const dxy10 = self.dxy[idx10];
            const dxy11 = self.dxy[idx11];

            const t_1 = subpx_x - @as(T, @floatFromInt(xi));
            const u_1 = subpx_y - @as(T, @floatFromInt(yi));
            const t_2 = t_1 * t_1;
            const u_2 = u_1 * u_1;
            const t_3 = t_1 * t_2;
            const u_3 = u_1 * u_2;

            const c00 = d00;
            const c01 = dy00;
            const c02 = -3.0 * d00 + 3.0 * d01 - 2.0 * dy00 - dy01;
            const c03 = 2.0 * d00 - 2.0 * d01 + dy00 + dy01;

            const c10 = dx00;
            const c11 = dxy00;
            const c12 = -3.0 * dx00 + 3.0 * dx01 - 2.0 * dxy00 - dxy01;
            const c13 = 2.0 * dx00 - 2.0 * dx01 + dxy00 + dxy01;

            const c20 = -3.0 * d00 + 3.0 * d10 - 2.0 * dx00 - dx10;
            const c21 = -3.0 * dy00 + 3.0 * dy10 - 2.0 * dxy00 - dxy10;
            const c22 = 9.0 * d00 - 9.0 * d10 + 9.0 * d11 - 9.0 * d01 +
                6.0 * dx00 + 3.0 * dx10 - 3.0 * dx11 - 6.0 * dx01 +
                6.0 * dy00 - 6.0 * dy10 - 3.0 * dy11 + 3.0 * dy01 +
                4.0 * dxy00 + 2.0 * dxy10 + dxy11 + 2.0 * dxy01;
            const c23 = -6.0 * d00 + 6.0 * d10 - 6.0 * d11 + 6.0 * d01 -
                4.0 * dx00 - 2.0 * dx10 + 2.0 * dx11 + 4.0 * dx01 -
                3.0 * dy00 + 3.0 * dy10 + 3.0 * dy11 - 3.0 * dy01 -
                2.0 * dxy00 - dxy10 - dxy11 - 2.0 * dxy01;

            const c30 = 2.0 * d00 - 2.0 * d10 + dx00 + dx10;
            const c31 = 2.0 * dy00 - 2.0 * dy10 + dxy00 + dxy10;
            const c32 = -6.0 * d00 + 6.0 * d10 - 6.0 * d11 + 6.0 * d01 -
                3.0 * dx00 - 3.0 * dx10 + 3.0 * dx11 + 3.0 * dx01 -
                4.0 * dy00 + 4.0 * dy10 + 2.0 * dy11 - 2.0 * dy01 -
                2.0 * dxy00 - 2.0 * dxy10 - dxy11 - dxy01;
            const c33 = 4.0 * d00 - 4.0 * d10 + 4.0 * d11 - 4.0 * d01 +
                2.0 * dx00 + 2.0 * dx10 - 2.0 * dx11 - 2.0 * dx01 +
                2.0 * dy00 - 2.0 * dy10 - 2.0 * dy11 + 2.0 * dy01 +
                dxy00 + dxy10 + dxy11 + dxy01;

            const row0 = c00 + c01 * u_1 + c02 * u_2 + c03 * u_3;
            const row1 = c10 + c11 * u_1 + c12 * u_2 + c13 * u_3;
            const row2 = c20 + c21 * u_1 + c22 * u_2 + c23 * u_3;
            const row3 = c30 + c31 * u_1 + c32 * u_2 + c33 * u_3;

            const drow0 = c01 + 2.0 * c02 * u_1 + 3.0 * c03 * u_2;
            const drow1 = c11 + 2.0 * c12 * u_1 + 3.0 * c13 * u_2;
            const drow2 = c21 + 2.0 * c22 * u_1 + 3.0 * c23 * u_2;
            const drow3 = c31 + 2.0 * c32 * u_1 + 3.0 * c33 * u_2;

            return InterpVals(T){
                .f = row0 + row1 * t_1 + row2 * t_2 + row3 * t_3,
                .dfdx = row1 + 2.0 * row2 * t_1 + 3.0 * row3 * t_2,
                .dfdy = drow0 + drow1 * t_1 + drow2 * t_2 + drow3 * t_3,
            };
        }

        pub fn eval(self: *const Self, subpx_x: T, subpx_y: T) T {
            return self.evalAndDerivs(subpx_x, subpx_y).f;
        }

        pub fn evalDx(self: *const Self, subpx_x: T, subpx_y: T) T {
            return self.evalAndDerivs(subpx_x, subpx_y).dfdx;
        }

        pub fn evalDy(self: *const Self, subpx_x: T, subpx_y: T) T {
            return self.evalAndDerivs(subpx_x, subpx_y).dfdy;
        }
    };
}

pub fn Interpolator(comptime T: type) type {
    return union(enum) {
        const Self = @This();

        bspline: Bspline(T),
        hermite: Hermite(T),

        pub fn init(
            allocator: std.mem.Allocator,
            exec: ?*parachunkexec.ParaChunkExecutor,
            routine: config.InterpRoutine,
            img: image_mod.Image,
        ) !Self {
            return switch (routine) {
                .bspline => .{ .bspline = try Bspline(T).init(allocator, exec, img) },
                .hermite => .{ .hermite = try Hermite(T).init(allocator, img) },
            };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            switch (self.*) {
                .bspline => |*bsp| bsp.deinit(allocator),
                .hermite => |*her| her.deinit(allocator),
            }
        }

        pub fn pxHori(self: *const Self) usize {
            return switch (self.*) {
                .bspline => |*bsp| bsp.px_hori,
                .hermite => |*her| her.px_hori,
            };
        }

        pub fn pxVert(self: *const Self) usize {
            return switch (self.*) {
                .bspline => |*bsp| bsp.px_vert,
                .hermite => |*her| her.px_vert,
            };
        }

        pub inline fn eval(self: *const Self, subpx_x: T, subpx_y: T) T {
            return switch (self.*) {
                .bspline => |*bsp| bsp.eval(subpx_x, subpx_y),
                .hermite => |*her| her.eval(subpx_x, subpx_y),
            };
        }

        pub inline fn evalDx(self: *const Self, subpx_x: T, subpx_y: T) T {
            return switch (self.*) {
                .bspline => |*bsp| bsp.evalDx(subpx_x, subpx_y),
                .hermite => |*her| her.evalDx(subpx_x, subpx_y),
            };
        }

        pub inline fn evalDy(self: *const Self, subpx_x: T, subpx_y: T) T {
            return switch (self.*) {
                .bspline => |*bsp| bsp.evalDy(subpx_x, subpx_y),
                .hermite => |*her| her.evalDy(subpx_x, subpx_y),
            };
        }

        pub inline fn evalAndDerivs(
            self: *const Self,
            subpx_x: T,
            subpx_y: T,
        ) InterpVals(T) {
            return switch (self.*) {
                .bspline => |*bsp| bsp.evalAndDerivs(subpx_x, subpx_y),
                .hermite => |*her| her.evalAndDerivs(subpx_x, subpx_y),
            };
        }
    };
}
