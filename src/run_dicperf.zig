// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const felix = @import("felix");

const Mode = enum {
    dic2d,
    dic3d,
};

const CliArgs = struct {
    mode: Mode = .dic2d,
    img_dir: []const u8 = "",
    prefix: []const u8 = "",
    roi_path: []const u8 = "",
    calib_path: []const u8 = "",
    save_dir: ?[]const u8 = null,
    gpu_profile_csv: ?[]const u8 = null,
    width: usize = 0,
    height: usize = 0,
    frames: usize = 1,
    subset_size: i32 = 31,
    subset_step: i32 = 1,
    threads: usize = 8,
    max_disp: i32 = 200,
    seed_x: ?i32 = null,
    seed_y: ?i32 = null,
    strategy: felix.CorrStrategy = .raster_simd,
    seed_strategy: felix.SeedStrategy = .fft_multi_win,
};

fn parseStrategy(name: []const u8) !felix.CorrStrategy {
    if (std.mem.eql(u8, name, "raster_simd")) {
        return .raster_simd;
    }
    if (std.mem.eql(u8, name, "rast_rel_simd")) {
        return .rast_rel_simd;
    }
    if (std.mem.eql(u8, name, "reliability_simd")) {
        return .reliability_simd;
    }
    if (std.mem.eql(u8, name, "raster_gpu")) {
        return .raster_gpu;
    }
    if (std.mem.eql(u8, name, "raster_repair_gpu")) {
        return .raster_repair_gpu;
    }
    return error.UnknownStrategy;
}

fn parseArgs(allocator: std.mem.Allocator, args: std.process.Args) !CliArgs {
    var parsed = CliArgs{};
    var iter = try std.process.Args.Iterator.initAllocator(args, allocator);
    defer iter.deinit();
    _ = iter.next();

    while (iter.next()) |arg| {
        if (std.mem.eql(u8, arg, "--mode")) {
            const val = iter.next() orelse return error.MissingArg;
            if (std.mem.eql(u8, val, "2d")) {
                parsed.mode = .dic2d;
            } else if (std.mem.eql(u8, val, "3d")) {
                parsed.mode = .dic3d;
            } else {
                return error.InvalidMode;
            }
        } else if (std.mem.eql(u8, arg, "--img-dir")) {
            parsed.img_dir = try allocator.dupe(
                u8,
                iter.next() orelse return error.MissingArg,
            );
        } else if (std.mem.eql(u8, arg, "--prefix")) {
            parsed.prefix = try allocator.dupe(
                u8,
                iter.next() orelse return error.MissingArg,
            );
        } else if (std.mem.eql(u8, arg, "--roi")) {
            parsed.roi_path = try allocator.dupe(
                u8,
                iter.next() orelse return error.MissingArg,
            );
        } else if (std.mem.eql(u8, arg, "--calib")) {
            parsed.calib_path = try allocator.dupe(
                u8,
                iter.next() orelse return error.MissingArg,
            );
        } else if (std.mem.eql(u8, arg, "--save-dir")) {
            parsed.save_dir = try allocator.dupe(
                u8,
                iter.next() orelse return error.MissingArg,
            );
        } else if (std.mem.eql(u8, arg, "--gpu-profile-csv")) {
            parsed.gpu_profile_csv = try allocator.dupe(
                u8,
                iter.next() orelse return error.MissingArg,
            );
        } else if (std.mem.eql(u8, arg, "--width")) {
            const val = iter.next() orelse return error.MissingArg;
            parsed.width = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, arg, "--height")) {
            const val = iter.next() orelse return error.MissingArg;
            parsed.height = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, arg, "--frames")) {
            const val = iter.next() orelse return error.MissingArg;
            parsed.frames = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, arg, "--subset-size")) {
            const val = iter.next() orelse return error.MissingArg;
            parsed.subset_size = try std.fmt.parseInt(i32, val, 10);
        } else if (std.mem.eql(u8, arg, "--subset-step")) {
            const val = iter.next() orelse return error.MissingArg;
            parsed.subset_step = try std.fmt.parseInt(i32, val, 10);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            const val = iter.next() orelse return error.MissingArg;
            parsed.threads = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.eql(u8, arg, "--max-disp")) {
            const val = iter.next() orelse return error.MissingArg;
            parsed.max_disp = try std.fmt.parseInt(i32, val, 10);
        } else if (std.mem.eql(u8, arg, "--seed-x")) {
            const val = iter.next() orelse return error.MissingArg;
            parsed.seed_x = try std.fmt.parseInt(i32, val, 10);
        } else if (std.mem.eql(u8, arg, "--seed-y")) {
            const val = iter.next() orelse return error.MissingArg;
            parsed.seed_y = try std.fmt.parseInt(i32, val, 10);
        } else if (std.mem.eql(u8, arg, "--strategy")) {
            const val = iter.next() orelse return error.MissingArg;
            parsed.strategy = try parseStrategy(val);
        } else if (std.mem.eql(u8, arg, "--seed-strategy")) {
            const val = iter.next() orelse return error.MissingArg;
            if (std.mem.eql(u8, val, "fft_multi_win")) {
                parsed.seed_strategy = .fft_multi_win;
            } else if (std.mem.eql(u8, val, "fft_multi_win_then_prev_frame")) {
                parsed.seed_strategy = .fft_multi_win_then_prev_frame;
            } else {
                return error.UnknownSeedStrategy;
            }
        }
    }
    return parsed;
}

fn loadRoiMask(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    expected_len: usize,
) ![]bool {
    const raw = try std.Io.Dir.cwd().readFileAlloc(
        io,
        path,
        allocator,
        .unlimited,
    );
    defer allocator.free(raw);
    if (raw.len != expected_len) {
        return error.RoiSizeMismatch;
    }
    const mask = try allocator.alloc(bool, expected_len);
    for (0..expected_len) |ii| {
        mask[ii] = raw[ii] != 0;
    }
    return mask;
}

fn writeSliceBin(
    comptime T: type,
    io: std.Io,
    dir_path: []const u8,
    file_name: []const u8,
    data: []const T,
) !void {
    var path_buf: [512]u8 = undefined;
    const full_path = try std.fmt.bufPrint(
        &path_buf,
        "{s}/{s}",
        .{ dir_path, file_name },
    );
    const bytes = std.mem.sliceAsBytes(data);
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = full_path,
        .data = bytes,
    });
}

fn saveLastFrame(
    io: std.Io,
    save_dir: []const u8,
    res: *const felix.DicResults,
    is_3d: bool,
    elapsed_ms: f64,
    valid_count: usize,
) !void {
    try std.Io.Dir.cwd().createDirPath(io, save_dir);
    const num_ss = res.num_ss;
    const last_off = (res.num_frames - 1) * num_ss;

    try writeSliceBin(i32, io, save_dir, "ss_x.bin", res.ss_x);
    try writeSliceBin(i32, io, save_dir, "ss_y.bin", res.ss_y);
    try writeSliceBin(
        f64,
        io,
        save_dir,
        "u.bin",
        res.u[last_off .. last_off + num_ss],
    );
    try writeSliceBin(
        f64,
        io,
        save_dir,
        "v.bin",
        res.v[last_off .. last_off + num_ss],
    );
    try writeSliceBin(
        f64,
        io,
        save_dir,
        "cost.bin",
        res.cost[last_off .. last_off + num_ss],
    );
    if (is_3d) {
        if (res.u_mm) |u_mm_arr| {
            try writeSliceBin(
                f64,
                io,
                save_dir,
                "u_mm.bin",
                u_mm_arr[last_off .. last_off + num_ss],
            );
        }
        if (res.v_mm) |v_mm_arr| {
            try writeSliceBin(
                f64,
                io,
                save_dir,
                "v_mm.bin",
                v_mm_arr[last_off .. last_off + num_ss],
            );
        }
        if (res.w_mm) |w_mm_arr| {
            try writeSliceBin(
                f64,
                io,
                save_dir,
                "w_mm.bin",
                w_mm_arr[last_off .. last_off + num_ss],
            );
        }
    }

    var meta_buf: [512]u8 = undefined;
    const meta = try std.fmt.bufPrint(
        &meta_buf,
        "num_frames={d}\nnum_ss={d}\nvalid={d}\nelapsed_ms={d:.3}\n",
        .{ res.num_frames, num_ss, valid_count, elapsed_ms },
    );
    var path_buf: [512]u8 = undefined;
    const meta_path = try std.fmt.bufPrint(
        &path_buf,
        "{s}/meta.txt",
        .{save_dir},
    );
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = meta_path,
        .data = meta,
    });
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const cli = try parseArgs(allocator, init.minimal.args);

    const expected_px = cli.width * cli.height;
    const roi_mask = try loadRoiMask(allocator, io, cli.roi_path, expected_px);
    defer allocator.free(roi_mask);

    const total_imgs = cli.frames + 1;
    var cam0_paths = try allocator.alloc([]const u8, total_imgs);
    defer {
        for (cam0_paths) |pp| {
            allocator.free(pp);
        }
        allocator.free(cam0_paths);
    }
    for (0..total_imgs) |ff| {
        cam0_paths[ff] = try std.fmt.allocPrint(
            allocator,
            "{s}/{s}_cam0_frame{d}.tiff",
            .{ cli.img_dir, cli.prefix, ff },
        );
    }

    var seed_buf: [1]felix.SeedPoint = undefined;
    const seeds_slice: []const felix.SeedPoint = if (cli.seed_x != null and
        cli.seed_y != null)
    blk: {
        seed_buf[0] = .{ .x = cli.seed_x.?, .y = cli.seed_y.? };
        break :blk seed_buf[0..1];
    } else &.{};

    const t0 = std.Io.Clock.awake.now(io);
    var res: felix.DicResults = undefined;
    if (cli.mode == .dic2d) {
        res = try felix.correlate2dFiles(allocator, io, cam0_paths, roi_mask, .{
            .subset_size = cli.subset_size,
            .subset_step = cli.subset_step,
            .max_disp = cli.max_disp,
            .corr_crit = .znssd,
            .shape_func = .affine,
            .optimizer = .icgn,
            .seed_strategy = cli.seed_strategy,
            .corr_strategy = cli.strategy,
            .gpu_profile_csv = cli.gpu_profile_csv,
            .threshold = 0.9,
            .num_threads = cli.threads,
            .seeds = seeds_slice,
        });
    } else {
        var cam1_paths = try allocator.alloc([]const u8, total_imgs);
        defer {
            for (cam1_paths) |pp| {
                allocator.free(pp);
            }
            allocator.free(cam1_paths);
        }
        for (0..total_imgs) |ff| {
            cam1_paths[ff] = try std.fmt.allocPrint(
                allocator,
                "{s}/{s}_cam1_frame{d}.tiff",
                .{ cli.img_dir, cli.prefix, ff },
            );
        }
        const calib = try felix.loadCalibFile(
            allocator,
            io,
            cli.calib_path,
            ',',
        );
        res = try felix.correlate3dFiles(
            allocator,
            io,
            cam0_paths,
            cam1_paths,
            roi_mask,
            calib,
            .{
                .subset_size = cli.subset_size,
                .subset_step = cli.subset_step,
                .max_disp = cli.max_disp,
                .corr_crit = .znssd,
                .shape_func = .affine,
                .optimizer = .icgn,
                .corr_strategy = cli.strategy,
                .threshold = 0.9,
                .num_threads = cli.threads,
                .seeds = seeds_slice,
            },
        );
    }
    defer felix.deinitDicResults(allocator, &res);

    const t1 = std.Io.Clock.awake.now(io);
    const ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6;

    const last_off = (res.num_frames - 1) * res.num_ss;
    var valid: usize = 0;
    for (0..res.num_ss) |ss| {
        const idx = last_off + ss;
        if (!std.math.isNan(res.cost[idx]) and !std.math.isNan(res.u[idx])) {
            valid += 1;
        }
    }

    if (cli.save_dir) |save_dir| {
        try saveLastFrame(
            io,
            save_dir,
            &res,
            cli.mode == .dic3d,
            ms,
            valid,
        );
    }

    std.debug.print(
        "RESULT mode={s} strategy={s} frames={d} num_ss={d} valid={d} " ++
            "elapsed_ms={d:.3}\n",
        .{
            @tagName(cli.mode),
            @tagName(cli.strategy),
            res.num_frames,
            res.num_ss,
            valid,
            ms,
        },
    );
}
