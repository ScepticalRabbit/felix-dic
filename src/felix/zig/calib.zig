// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");

pub const CamIntrinsics = struct {
    fx: f64 = 0.0,
    fy: f64 = 0.0,
    fs: f64 = 0.0,
    cx: f64 = 0.0,
    cy: f64 = 0.0,
    distortion: [5]f64 = @splat(0.0),
};

pub const Calib = struct {
    cam0: CamIntrinsics = .{},
    cam1: CamIntrinsics = .{},
    translation: [3]f64 = @splat(0.0),
    rotation: [3]f64 = @splat(0.0),
};

pub const CalibError = error{
    MissingParameter,
    InvalidFormat,
    OutOfMemory,
};

fn assignParam(calib: *Calib, name: []const u8, val: f64) bool {
    if (std.mem.eql(u8, name, "cam0_fx_px")) {
        calib.cam0.fx = val;
    } else if (std.mem.eql(u8, name, "cam0_fy_px")) {
        calib.cam0.fy = val;
    } else if (std.mem.eql(u8, name, "cam0_fs_px")) {
        calib.cam0.fs = val;
    } else if (std.mem.eql(u8, name, "cam0_cx_px")) {
        calib.cam0.cx = val;
    } else if (std.mem.eql(u8, name, "cam0_cy_px")) {
        calib.cam0.cy = val;
    } else if (std.mem.eql(u8, name, "cam0_k1")) {
        calib.cam0.distortion[0] = val;
    } else if (std.mem.eql(u8, name, "cam0_k2")) {
        calib.cam0.distortion[1] = val;
    } else if (std.mem.eql(u8, name, "cam0_p1")) {
        calib.cam0.distortion[2] = val;
    } else if (std.mem.eql(u8, name, "cam0_p2")) {
        calib.cam0.distortion[3] = val;
    } else if (std.mem.eql(u8, name, "cam0_k3")) {
        calib.cam0.distortion[4] = val;
    } else if (std.mem.eql(u8, name, "cam1_fx_px")) {
        calib.cam1.fx = val;
    } else if (std.mem.eql(u8, name, "cam1_fy_px")) {
        calib.cam1.fy = val;
    } else if (std.mem.eql(u8, name, "cam1_fs_px")) {
        calib.cam1.fs = val;
    } else if (std.mem.eql(u8, name, "cam1_cx_px")) {
        calib.cam1.cx = val;
    } else if (std.mem.eql(u8, name, "cam1_cy_px")) {
        calib.cam1.cy = val;
    } else if (std.mem.eql(u8, name, "cam1_k1")) {
        calib.cam1.distortion[0] = val;
    } else if (std.mem.eql(u8, name, "cam1_k2")) {
        calib.cam1.distortion[1] = val;
    } else if (std.mem.eql(u8, name, "cam1_p1")) {
        calib.cam1.distortion[2] = val;
    } else if (std.mem.eql(u8, name, "cam1_p2")) {
        calib.cam1.distortion[3] = val;
    } else if (std.mem.eql(u8, name, "cam1_k3")) {
        calib.cam1.distortion[4] = val;
    } else if (std.mem.eql(u8, name, "tx_mm")) {
        calib.translation[0] = val;
    } else if (std.mem.eql(u8, name, "ty_mm")) {
        calib.translation[1] = val;
    } else if (std.mem.eql(u8, name, "tz_mm")) {
        calib.translation[2] = val;
    } else if (std.mem.eql(u8, name, "theta_deg")) {
        calib.rotation[0] = val;
    } else if (std.mem.eql(u8, name, "phi_deg")) {
        calib.rotation[1] = val;
    } else if (std.mem.eql(u8, name, "psi_deg")) {
        calib.rotation[2] = val;
    } else {
        return false;
    }
    return true;
}

/// Loads stereo camera calibration parameters from a two-column CSV/text file
/// matching `pyvale.calib.loadtxt`.
pub fn loadCalibFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    delimiter: u8,
) !Calib {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        path,
        allocator,
        .limited(1024 * 1024),
    );
    defer allocator.free(bytes);

    var calib = Calib{};
    var found_count: usize = 0;

    var line_it = std.mem.splitScalar(u8, bytes, '\n');
    while (line_it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) {
            continue;
        }
        const sep = std.mem.indexOfScalar(u8, line, delimiter) orelse {
            return CalibError.InvalidFormat;
        };
        const key = std.mem.trim(u8, line[0..sep], " \t\"");
        const rest = line[sep + 1 ..];
        const next_sep = std.mem.indexOfScalar(u8, rest, delimiter) orelse rest.len;
        const val_str = std.mem.trim(u8, rest[0..next_sep], " \t\"");
        const val = std.fmt.parseFloat(f64, val_str) catch return CalibError.InvalidFormat;
        if (assignParam(&calib, key, val)) {
            found_count += 1;
        }
    }

    if (found_count < 26) {
        return CalibError.MissingParameter;
    }
    return calib;
}
