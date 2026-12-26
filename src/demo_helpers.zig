// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)

const std = @import("std");
const felix = @import("felix");

pub fn writeStereoCsv(
    allocator: std.mem.Allocator,
    io: std.Io,
    directory: []const u8,
    result: *const felix.DicResults,
) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, directory);
    for (0..result.num_frames) |frame| {
        const path = try std.fmt.allocPrint(allocator, "{s}/stereo_{d}.csv", .{ directory, frame });
        defer allocator.free(path);
        const file = try cwd.createFile(io, path, .{});
        defer file.close(io);

        var buffer: [16384]u8 = undefined;
        var file_writer = file.writer(io, &buffer);
        const writer = &file_writer.interface;
        try writer.writeAll(
            "subset_x,subset_y,disp_u,disp_v,disparity_u,disparity_v," ++
                "x_mm,y_mm,z_mm,u_mm,v_mm,w_mm,converged,stereo_converged," ++
                "cost,stereo_cost,num_iter,stereo_num_iter,epi_dist_px\n",
        );
        for (0..result.num_ss) |subset| {
            const index = frame * result.num_ss + subset;
            try writer.print(
                "{d},{d},{d:.12},{d:.12},{d:.12},{d:.12}," ++
                    "{d:.12},{d:.12},{d:.12},{d:.12},{d:.12},{d:.12},{d},{d}," ++
                    "{d:.12},{d:.12},{d},{d},{d:.12}\n",
                .{
                    result.ss_x[subset],         result.ss_y[subset],
                    result.u[index],             result.v[index],
                    result.disparity_u.?[index], result.disparity_v.?[index],
                    result.x_mm.?[index],        result.y_mm.?[index],
                    result.z_mm.?[index],        result.u_mm.?[index],
                    result.v_mm.?[index],        result.w_mm.?[index],
                    result.converged[index],     result.stereo_converged.?[index],
                    result.cost[index],          result.stereo_cost.?[index],
                    result.niter[index],         result.stereo_niter.?[index],
                    result.epi_dist_px.?[index],
                },
            );
        }
        try writer.flush();
    }
}

pub fn demoThreads(init: std.process.Init, default: usize) !usize {
    const value = init.environ_map.get("FELIX_DEMO_THREADS") orelse return default;
    return std.fmt.parseInt(usize, value, 10);
}
