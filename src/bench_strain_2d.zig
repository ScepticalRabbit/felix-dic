// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const felix = @import("felix");

fn parseUsizeArg(val: []const u8) !usize {
    return std.fmt.parseInt(usize, val, 10);
}

fn medianF64(allocator: std.mem.Allocator, vals: []const f64) !f64 {
    const sorted = try allocator.dupe(f64, vals);
    defer allocator.free(sorted);
    std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
    const mid = sorted.len / 2;
    if (sorted.len % 2 == 1) {
        return sorted[mid];
    }
    return 0.5 * (sorted[mid - 1] + sorted[mid]);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var runs: usize = 5;
    var threads: usize = 1;
    var nx: usize = 150;
    var ny: usize = 150;
    var frames: usize = 10;
    var window_size: usize = 5;
    var poly_order: felix.PolyOrder = .q9;
    var form: felix.StrainForm = .hencky;

    var args = try init.minimal.args.iterateAllocator(allocator);
    defer args.deinit();
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--runs")) {
            if (args.next()) |v| runs = try parseUsizeArg(v);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            if (args.next()) |v| threads = try parseUsizeArg(v);
        } else if (std.mem.eql(u8, arg, "--nx")) {
            if (args.next()) |v| nx = try parseUsizeArg(v);
        } else if (std.mem.eql(u8, arg, "--ny")) {
            if (args.next()) |v| ny = try parseUsizeArg(v);
        } else if (std.mem.eql(u8, arg, "--frames")) {
            if (args.next()) |v| frames = try parseUsizeArg(v);
        } else if (std.mem.eql(u8, arg, "--window-size")) {
            if (args.next()) |v| window_size = try parseUsizeArg(v);
        } else if (std.mem.eql(u8, arg, "--poly")) {
            if (args.next()) |v| {
                if (std.mem.eql(u8, v, "q4")) poly_order = .q4;
                if (std.mem.eql(u8, v, "q9")) poly_order = .q9;
            }
        } else if (std.mem.eql(u8, arg, "--form")) {
            if (args.next()) |v| {
                if (std.mem.eql(u8, v, "green")) form = .green;
                if (std.mem.eql(u8, v, "almansi")) form = .almansi;
                if (std.mem.eql(u8, v, "hencky")) form = .hencky;
                if (std.mem.eql(u8, v, "biot_lagrange")) form = .biot_lagrange;
                if (std.mem.eql(u8, v, "biot_euler")) form = .biot_euler;
            }
        }
    }

    const nwin = nx * ny;
    const total = frames * nwin;
    const ss_x = try allocator.alloc(i32, nwin);
    defer allocator.free(ss_x);
    const ss_y = try allocator.alloc(i32, nwin);
    defer allocator.free(ss_y);
    const u = try allocator.alloc(f64, total);
    defer allocator.free(u);
    const v = try allocator.alloc(f64, total);
    defer allocator.free(v);

    for (0..ny) |jj| {
        for (0..nx) |ii| {
            ss_x[jj * nx + ii] = @intCast(ii * 10);
            ss_y[jj * nx + ii] = @intCast(jj * 10);
        }
    }
    for (0..frames) |ff| {
        const scale = 0.01 * @as(f64, @floatFromInt(ff + 1));
        const foff = ff * nwin;
        for (0..ny) |jj| {
            const yf: f64 = @floatFromInt(jj * 10);
            for (0..nx) |ii| {
                const xf: f64 = @floatFromInt(ii * 10);
                u[foff + jj * nx + ii] = scale * (0.02 * xf + 0.01 * yf);
                v[foff + jj * nx + ii] = scale * (-0.005 * xf + 0.015 * yf);
            }
        }
    }

    const input = felix.StrainInput{
        .nss_x = nx,
        .nss_y = ny,
        .num_frames = frames,
        .ss_x = ss_x,
        .ss_y = ss_y,
        .u = u,
        .v = v,
    };
    const conf = felix.StrainConfig{
        .window_size = window_size,
        .poly_order = poly_order,
        .form = form,
        .partial_window = 1.0,
        .num_threads = threads,
    };

    // Warmup
    {
        var warm = try felix.calculateStrain(allocator, io, input, conf);
        felix.deinitStrainResults(allocator, &warm);
    }

    const times_ms = try allocator.alloc(f64, runs);
    defer allocator.free(times_ms);

    for (0..runs) |rr| {
        const t0 = std.Io.Clock.awake.now(io);
        var res = try felix.calculateStrain(allocator, io, input, conf);
        const t1 = std.Io.Clock.awake.now(io);
        felix.deinitStrainResults(allocator, &res);
        const elapsed_ns = t0.durationTo(t1).nanoseconds;
        times_ms[rr] = @as(f64, @floatFromInt(elapsed_ns)) / 1.0e6;
    }

    const med_ms = try medianF64(allocator, times_ms);
    const windows_per_s = @as(f64, @floatFromInt(total)) / (med_ms / 1000.0);

    std.debug.print(
        "{{\"benchmark\":\"strain_2d\",\"poly\":\"{s}\",\"form\":\"{s}\"," ++
            "\"grid\":\"{d}x{d}\",\"frames\":{d},\"threads\":{d}," ++
            "\"median_ms\":{d:.3},\"windows_per_s\":{d:.1}}}\n",
        .{
            @tagName(poly_order),
            @tagName(form),
            nx,
            ny,
            frames,
            threads,
            med_ms,
            windows_per_s,
        },
    );
}
