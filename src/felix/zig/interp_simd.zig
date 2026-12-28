// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const buildconfig = @import("buildconfig.zig");
const interp_mod = @import("interp.zig");

pub fn InterpDerivsVec(comptime T: type, comptime W: comptime_int) type {
    return struct {
        val: @Vector(W, T),
        dx: @Vector(W, T),
        dy: @Vector(W, T),
    };
}

inline fn basisVec(
    comptime T: type,
    comptime W: comptime_int,
    tt: @Vector(W, T),
) [4]@Vector(W, T) {
    const VecWT = @Vector(W, T);
    const one: VecWT = @splat(1.0);
    const inv6: VecWT = @splat(1.0 / 6.0);
    const two3: VecWT = @splat(2.0 / 3.0);
    const half: VecWT = @splat(0.5);
    const one_m_t = one - tt;
    const t_sq = tt * tt;
    const t_cu = t_sq * tt;
    return .{
        inv6 * one_m_t * one_m_t * one_m_t,
        two3 - t_sq + half * t_cu,
        inv6 * (one + @as(VecWT, @splat(3.0)) * (tt + t_sq - t_cu)),
        inv6 * t_cu,
    };
}

inline fn basisDerivVec(
    comptime T: type,
    comptime W: comptime_int,
    tt: @Vector(W, T),
) [4]@Vector(W, T) {
    const VecWT = @Vector(W, T);
    const one: VecWT = @splat(1.0);
    const half: VecWT = @splat(0.5);
    const one_m_t = one - tt;
    const t_sq = tt * tt;
    return .{
        @as(VecWT, @splat(-0.5)) * one_m_t * one_m_t,
        @as(VecWT, @splat(1.5)) * t_sq - @as(VecWT, @splat(2.0)) * tt,
        half + tt - @as(VecWT, @splat(1.5)) * t_sq,
        half * t_sq,
    };
}

pub inline fn evalBsplineVec(
    comptime InterpF: type,
    comptime W: comptime_int,
    bs: *const interp_mod.Bspline(InterpF),
    subpx_x: @Vector(W, InterpF),
    subpx_y: @Vector(W, InterpF),
) @Vector(W, InterpF) {
    const VecWF = @Vector(W, InterpF);
    const VecWU = @Vector(W, usize);
    const zero: VecWF = @splat(0.0);
    const max_x: VecWF = @splat(@as(InterpF, @floatFromInt(bs.px_hori - 1)));
    const max_y: VecWF = @splat(@as(InterpF, @floatFromInt(bs.px_vert - 1)));

    const clamped_x = @min(@max(subpx_x, zero), max_x);
    const clamped_y = @min(@max(subpx_y, zero), max_y);

    const ix_base_v: VecWU = @intFromFloat(clamped_x);
    const iy_base_v: VecWU = @intFromFloat(clamped_y);
    const tx = clamped_x - @as(VecWF, @floatFromInt(ix_base_v));
    const ty = clamped_y - @as(VecWF, @floatFromInt(iy_base_v));

    const bx = basisVec(InterpF, W, tx);
    const by = basisVec(InterpF, W, ty);

    const stride = bs.padded_hori;
    const coeffs = bs.coeff_padded;

    const ix_arr: [W]usize = ix_base_v;
    const iy_arr: [W]usize = iy_base_v;

    var base_offs: [W]usize = undefined;
    inline for (0..W) |ll| {
        base_offs[ll] = (iy_arr[ll] + 1) * stride + (ix_arr[ll] + 1);
    }

    var total: VecWF = @splat(0.0);
    inline for (0..4) |rr| {
        var row_acc: VecWF = @splat(0.0);
        const row_off = rr * stride;
        inline for (0..4) |cc| {
            var c_arr: [W]InterpF = undefined;
            inline for (0..W) |ll| {
                c_arr[ll] = coeffs[base_offs[ll] + row_off + cc];
            }
            const c_vec: VecWF = c_arr;
            row_acc = @mulAdd(VecWF, c_vec, bx[cc], row_acc);
        }
        total = @mulAdd(VecWF, row_acc, by[rr], total);
    }
    return total;
}

pub inline fn evalAndDerivsBsplineVec(
    comptime InterpF: type,
    comptime W: comptime_int,
    bs: *const interp_mod.Bspline(InterpF),
    subpx_x: @Vector(W, InterpF),
    subpx_y: @Vector(W, InterpF),
) InterpDerivsVec(InterpF, W) {
    const VecWF = @Vector(W, InterpF);
    const VecWU = @Vector(W, usize);
    const zero: VecWF = @splat(0.0);
    const max_x: VecWF = @splat(@as(InterpF, @floatFromInt(bs.px_hori - 1)));
    const max_y: VecWF = @splat(@as(InterpF, @floatFromInt(bs.px_vert - 1)));

    const clamped_x = @min(@max(subpx_x, zero), max_x);
    const clamped_y = @min(@max(subpx_y, zero), max_y);

    const ix_base_v: VecWU = @intFromFloat(clamped_x);
    const iy_base_v: VecWU = @intFromFloat(clamped_y);
    const tx = clamped_x - @as(VecWF, @floatFromInt(ix_base_v));
    const ty = clamped_y - @as(VecWF, @floatFromInt(iy_base_v));

    const bx = basisVec(InterpF, W, tx);
    const by = basisVec(InterpF, W, ty);
    const dbx = basisDerivVec(InterpF, W, tx);
    const dby = basisDerivVec(InterpF, W, ty);

    const stride = bs.padded_hori;
    const coeffs = bs.coeff_padded;

    const ix_arr: [W]usize = ix_base_v;
    const iy_arr: [W]usize = iy_base_v;

    var base_offs: [W]usize = undefined;
    inline for (0..W) |ll| {
        base_offs[ll] = (iy_arr[ll] + 1) * stride + (ix_arr[ll] + 1);
    }

    var val: VecWF = @splat(0.0);
    var dx: VecWF = @splat(0.0);
    var dy: VecWF = @splat(0.0);
    inline for (0..4) |rr| {
        var row_v: VecWF = @splat(0.0);
        var row_dx: VecWF = @splat(0.0);
        const row_off = rr * stride;
        inline for (0..4) |cc| {
            var c_arr: [W]InterpF = undefined;
            inline for (0..W) |ll| {
                c_arr[ll] = coeffs[base_offs[ll] + row_off + cc];
            }
            const c_vec: VecWF = c_arr;
            row_v = @mulAdd(VecWF, c_vec, bx[cc], row_v);
            row_dx = @mulAdd(VecWF, c_vec, dbx[cc], row_dx);
        }
        val = @mulAdd(VecWF, row_v, by[rr], val);
        dx = @mulAdd(VecWF, row_dx, by[rr], dx);
        dy = @mulAdd(VecWF, row_v, dby[rr], dy);
    }
    return .{ .val = val, .dx = dx, .dy = dy };
}

pub inline fn evalBsplineInner(
    comptime InterpF: type,
    bs: *const interp_mod.Bspline(InterpF),
    subpx_x: InterpF,
    subpx_y: InterpF,
) InterpF {
    const Vec4 = @Vector(4, InterpF);
    const max_x: InterpF = @floatFromInt(bs.px_hori - 1);
    const max_y: InterpF = @floatFromInt(bs.px_vert - 1);
    const clamped_x = std.math.clamp(subpx_x, 0.0, max_x);
    const clamped_y = std.math.clamp(subpx_y, 0.0, max_y);

    const ix_base: usize = @intFromFloat(clamped_x);
    const iy_base: usize = @intFromFloat(clamped_y);
    const tx = clamped_x - @as(InterpF, @floatFromInt(ix_base));
    const ty = clamped_y - @as(InterpF, @floatFromInt(iy_base));

    const one_m_tx = 1.0 - tx;
    const tx2 = tx * tx;
    const tx3 = tx2 * tx;
    const bx: Vec4 = .{
        (1.0 / 6.0) * one_m_tx * one_m_tx * one_m_tx,
        (2.0 / 3.0) - tx2 + 0.5 * tx3,
        (1.0 / 6.0) * (1.0 + 3.0 * (tx + tx2 - tx3)),
        (1.0 / 6.0) * tx3,
    };

    const one_m_ty = 1.0 - ty;
    const ty2 = ty * ty;
    const ty3 = ty2 * ty;
    const by = [4]InterpF{
        (1.0 / 6.0) * one_m_ty * one_m_ty * one_m_ty,
        (2.0 / 3.0) - ty2 + 0.5 * ty3,
        (1.0 / 6.0) * (1.0 + 3.0 * (ty + ty2 - ty3)),
        (1.0 / 6.0) * ty3,
    };

    const stride = bs.padded_hori;
    const base = (iy_base + 1) * stride + (ix_base + 1);
    const coeffs = bs.coeff_padded;

    const r0: Vec4 = coeffs[base..][0..4].*;
    const r1: Vec4 = coeffs[base + stride ..][0..4].*;
    const r2: Vec4 = coeffs[base + 2 * stride ..][0..4].*;
    const r3: Vec4 = coeffs[base + 3 * stride ..][0..4].*;

    var acc: Vec4 = r0 * @as(Vec4, @splat(by[0]));
    acc = @mulAdd(Vec4, r1, @as(Vec4, @splat(by[1])), acc);
    acc = @mulAdd(Vec4, r2, @as(Vec4, @splat(by[2])), acc);
    acc = @mulAdd(Vec4, r3, @as(Vec4, @splat(by[3])), acc);
    return @reduce(.Add, acc * bx);
}

pub inline fn evalAndDerivsBsplineInner(
    comptime InterpF: type,
    bs: *const interp_mod.Bspline(InterpF),
    subpx_x: InterpF,
    subpx_y: InterpF,
) interp_mod.InterpVals(InterpF) {
    const Vec4 = @Vector(4, InterpF);
    const max_x: InterpF = @floatFromInt(bs.px_hori - 1);
    const max_y: InterpF = @floatFromInt(bs.px_vert - 1);
    const clamped_x = std.math.clamp(subpx_x, 0.0, max_x);
    const clamped_y = std.math.clamp(subpx_y, 0.0, max_y);

    const ix_base: usize = @intFromFloat(clamped_x);
    const iy_base: usize = @intFromFloat(clamped_y);
    const tx = clamped_x - @as(InterpF, @floatFromInt(ix_base));
    const ty = clamped_y - @as(InterpF, @floatFromInt(iy_base));

    const one_m_tx = 1.0 - tx;
    const tx2 = tx * tx;
    const tx3 = tx2 * tx;
    const bx: Vec4 = .{
        (1.0 / 6.0) * one_m_tx * one_m_tx * one_m_tx,
        (2.0 / 3.0) - tx2 + 0.5 * tx3,
        (1.0 / 6.0) * (1.0 + 3.0 * (tx + tx2 - tx3)),
        (1.0 / 6.0) * tx3,
    };
    const dbx: Vec4 = .{
        -0.5 * one_m_tx * one_m_tx,
        1.5 * tx2 - 2.0 * tx,
        0.5 + tx - 1.5 * tx2,
        0.5 * tx2,
    };

    const one_m_ty = 1.0 - ty;
    const ty2 = ty * ty;
    const ty3 = ty2 * ty;
    const by = [4]InterpF{
        (1.0 / 6.0) * one_m_ty * one_m_ty * one_m_ty,
        (2.0 / 3.0) - ty2 + 0.5 * ty3,
        (1.0 / 6.0) * (1.0 + 3.0 * (ty + ty2 - ty3)),
        (1.0 / 6.0) * ty3,
    };
    const dby = [4]InterpF{
        -0.5 * one_m_ty * one_m_ty,
        1.5 * ty2 - 2.0 * ty,
        0.5 + ty - 1.5 * ty2,
        0.5 * ty2,
    };

    const stride = bs.padded_hori;
    const base = (iy_base + 1) * stride + (ix_base + 1);
    const coeffs = bs.coeff_padded;

    const r0: Vec4 = coeffs[base..][0..4].*;
    const r1: Vec4 = coeffs[base + stride ..][0..4].*;
    const r2: Vec4 = coeffs[base + 2 * stride ..][0..4].*;
    const r3: Vec4 = coeffs[base + 3 * stride ..][0..4].*;

    var acc_y: Vec4 = r0 * @as(Vec4, @splat(by[0]));
    acc_y = @mulAdd(Vec4, r1, @as(Vec4, @splat(by[1])), acc_y);
    acc_y = @mulAdd(Vec4, r2, @as(Vec4, @splat(by[2])), acc_y);
    acc_y = @mulAdd(Vec4, r3, @as(Vec4, @splat(by[3])), acc_y);

    var acc_dy: Vec4 = r0 * @as(Vec4, @splat(dby[0]));
    acc_dy = @mulAdd(Vec4, r1, @as(Vec4, @splat(dby[1])), acc_dy);
    acc_dy = @mulAdd(Vec4, r2, @as(Vec4, @splat(dby[2])), acc_dy);
    acc_dy = @mulAdd(Vec4, r3, @as(Vec4, @splat(dby[3])), acc_dy);

    return .{
        .f = @reduce(.Add, acc_y * bx),
        .dfdx = @reduce(.Add, acc_y * dbx),
        .dfdy = @reduce(.Add, acc_dy * bx),
    };
}

pub inline fn evalVec(
    comptime InterpF: type,
    comptime W: comptime_int,
    interp: *const interp_mod.Interpolator(InterpF),
    subpx_x: @Vector(W, InterpF),
    subpx_y: @Vector(W, InterpF),
) @Vector(W, InterpF) {
    return switch (interp.*) {
        .bspline => |*bs| if (comptime buildconfig.bspline_simd_mode == .inner) blk: {
            const x_arr: [W]InterpF = subpx_x;
            const y_arr: [W]InterpF = subpx_y;
            var out: [W]InterpF = undefined;
            inline for (0..W) |ll| {
                out[ll] = evalBsplineInner(InterpF, bs, x_arr[ll], y_arr[ll]);
            }
            break :blk out;
        } else evalBsplineVec(InterpF, W, bs, subpx_x, subpx_y),
        .hermite => |*hm| blk: {
            const x_arr: [W]InterpF = subpx_x;
            const y_arr: [W]InterpF = subpx_y;
            var out: [W]InterpF = undefined;
            inline for (0..W) |ll| {
                out[ll] = hm.eval(x_arr[ll], y_arr[ll]);
            }
            break :blk out;
        },
    };
}

pub inline fn evalAndDerivsVec(
    comptime InterpF: type,
    comptime W: comptime_int,
    interp: *const interp_mod.Interpolator(InterpF),
    subpx_x: @Vector(W, InterpF),
    subpx_y: @Vector(W, InterpF),
) InterpDerivsVec(InterpF, W) {
    return switch (interp.*) {
        .bspline => |*bs| if (comptime buildconfig.bspline_simd_mode == .inner) blk: {
            const x_arr: [W]InterpF = subpx_x;
            const y_arr: [W]InterpF = subpx_y;
            var v_arr: [W]InterpF = undefined;
            var dx_arr: [W]InterpF = undefined;
            var dy_arr: [W]InterpF = undefined;
            inline for (0..W) |ll| {
                const res = evalAndDerivsBsplineInner(InterpF, bs, x_arr[ll], y_arr[ll]);
                v_arr[ll] = res.f;
                dx_arr[ll] = res.dfdx;
                dy_arr[ll] = res.dfdy;
            }
            break :blk .{ .val = v_arr, .dx = dx_arr, .dy = dy_arr };
        } else evalAndDerivsBsplineVec(InterpF, W, bs, subpx_x, subpx_y),
        .hermite => |*hm| blk: {
            const x_arr: [W]InterpF = subpx_x;
            const y_arr: [W]InterpF = subpx_y;
            var v_arr: [W]InterpF = undefined;
            var dx_arr: [W]InterpF = undefined;
            var dy_arr: [W]InterpF = undefined;
            inline for (0..W) |ll| {
                const res = hm.evalAndDerivs(x_arr[ll], y_arr[ll]);
                v_arr[ll] = res.f;
                dx_arr[ll] = res.dfdx;
                dy_arr[ll] = res.dfdy;
            }
            break :blk .{ .val = v_arr, .dx = dx_arr, .dy = dy_arr };
        },
    };
}
