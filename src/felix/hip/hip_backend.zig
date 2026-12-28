// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const hip_c = @import("felix_hip_c");

pub const HipError = error{
    HipRuntimeError,
    HipFftError,
    HipInvalidArgument,
    HipUnsupportedConfig,
    OutOfMemory,
};

pub fn MwLevelDesc(comptime T: type) type {
    return struct {
        num_ss: usize,
        grid_nx: i32,
        grid_ny: i32,
        step: i32,
        ss_size: i32,
        search_area: i32,
        coords: []const T,
        active_ss: []const u8,
        mask: []const i32,
        seed_count: ?[]const u8,
        seed_idx: ?[]const i32,
    };
}

pub fn RasterConfig(comptime T: type) type {
    return struct {
        px_hori: i32,
        px_vert: i32,
        ss_size: i32,
        max_iter: i32,
        out_of_frame_policy: i32,
        fft_filter: bool,
        fft_filter_radius: i32,
        gpu_chunk_size: i32 = 65536,
        fft_use_f32: bool = true,
        temporal_seeding: bool = false,
        image_filter_kernel: i32 = 1,
        interp_routine: i32 = 0,
        corr_crit: i32 = 2,
        shape_func: i32 = 1,
        optimizer: i32 = 0,
        precision: T,
        threshold: T,
        fft_filter_threshold: T,
        fft_filter_corr_power: T,
        image_filter_sigma: T = 0.0,
    };
}

pub const Timings = hip_c.FelixHipTimings;
pub const Workspace = hip_c.FelixHipWorkspace;

pub fn createWorkspace() HipError!*Workspace {
    return hip_c.felix_hip_workspace_create() orelse error.HipRuntimeError;
}

pub fn destroyWorkspace(ws: *Workspace) void {
    hip_c.felix_hip_workspace_destroy(ws);
}

pub fn invalidateWorkspaceRef(ws: *Workspace) void {
    hip_c.felix_hip_workspace_invalidate_ref(ws);
}

pub fn RasterResults(comptime T: type) type {
    return struct {
        u: []T,
        v: []T,
        cost: []T,
        ftol: []T,
        xtol: []T,
        iter: []i32,
        converged: []u8,
        valid_match: []u8,
        p: []T,
        timings: ?*Timings = null,
        workspace: ?*Workspace = null,
    };
}

pub fn checkStatus(status: c_int) HipError!void {
    return switch (status) {
        hip_c.FELIX_HIP_OK => {},
        hip_c.FELIX_HIP_ERR_RUNTIME => error.HipRuntimeError,
        hip_c.FELIX_HIP_ERR_FFT => error.HipFftError,
        hip_c.FELIX_HIP_ERR_INVALID_ARG => error.HipInvalidArgument,
        hip_c.FELIX_HIP_ERR_UNSUPPORTED => error.HipUnsupportedConfig,
        else => error.HipRuntimeError,
    };
}

pub fn smokeAdd(
    comptime T: type,
    lhs: []const T,
    rhs: []const T,
    out: []T,
) HipError!void {
    if (lhs.len != rhs.len or lhs.len != out.len) {
        return error.HipInvalidArgument;
    }
    const status = switch (T) {
        f32 => hip_c.felix_hip_smoke_add_f32(lhs.ptr, rhs.ptr, out.ptr, lhs.len),
        f64 => hip_c.felix_hip_smoke_add_f64(lhs.ptr, rhs.ptr, out.ptr, lhs.len),
        else => @compileError("Unsupported Felix GPU floating-point type."),
    };
    try checkStatus(status);
}

pub fn smokeFftRoundtrip(
    comptime T: type,
    rows: usize,
    cols: usize,
    input: []const T,
    out: []T,
) HipError!void {
    if (input.len != rows * cols or out.len != rows * cols) {
        return error.HipInvalidArgument;
    }
    const status = switch (T) {
        f32 => hip_c.felix_hip_smoke_fft_f32(rows, cols, input.ptr, out.ptr),
        f64 => hip_c.felix_hip_smoke_fft_f64(rows, cols, input.ptr, out.ptr),
        else => @compileError("Unsupported Felix GPU floating-point type."),
    };
    try checkStatus(status);
}

pub fn gaussianFilter(
    comptime T: type,
    width: usize,
    height: usize,
    kernel_size: i32,
    sigma: f64,
    img_in: []const T,
    img_out: []T,
) HipError!void {
    const num_px = width * height;
    if (img_in.len != num_px or img_out.len != num_px) {
        return error.HipInvalidArgument;
    }
    const status = switch (T) {
        f32 => hip_c.felix_hip_gaussian_filter_f32(
            width,
            height,
            kernel_size,
            sigma,
            img_in.ptr,
            img_out.ptr,
        ),
        f64 => hip_c.felix_hip_gaussian_filter_f64(
            width,
            height,
            kernel_size,
            sigma,
            img_in.ptr,
            img_out.ptr,
        ),
        else => @compileError("Unsupported Felix GPU floating-point type."),
    };
    try checkStatus(status);
}

pub fn bsplinePrefilter(
    comptime T: type,
    width: usize,
    height: usize,
    img_in: []const T,
    coeff_padded_out: []T,
) HipError!void {
    const padded_len = (width + 4) * (height + 4);
    if (img_in.len != width * height or coeff_padded_out.len != padded_len) {
        return error.HipInvalidArgument;
    }
    const status = switch (T) {
        f32 => hip_c.felix_hip_bspline_prefilter_f32(
            width,
            height,
            img_in.ptr,
            coeff_padded_out.ptr,
        ),
        f64 => hip_c.felix_hip_bspline_prefilter_f64(
            width,
            height,
            img_in.ptr,
            coeff_padded_out.ptr,
        ),
        else => @compileError("Unsupported Felix GPU floating-point type."),
    };
    try checkStatus(status);
}

fn toCLevel(comptime T: type, comptime CLevelT: type, lvl: MwLevelDesc(T)) CLevelT {
    return .{
        .num_ss = lvl.num_ss,
        .grid_nx = lvl.grid_nx,
        .grid_ny = lvl.grid_ny,
        .step = lvl.step,
        .ss_size = lvl.ss_size,
        .search_area = lvl.search_area,
        .coords = if (lvl.coords.len > 0) lvl.coords.ptr else null,
        .active_ss = if (lvl.active_ss.len > 0) lvl.active_ss.ptr else null,
        .mask = if (lvl.mask.len > 0) lvl.mask.ptr else null,
        .seed_count = if (lvl.seed_count) |sc|
            (if (sc.len > 0) sc.ptr else null)
        else
            null,
        .seed_idx = if (lvl.seed_idx) |si|
            (if (si.len > 0) si.ptr else null)
        else
            null,
    };
}

fn toCConfig(comptime T: type, comptime CCfgT: type, cfg: RasterConfig(T)) CCfgT {
    return .{
        .px_hori = cfg.px_hori,
        .px_vert = cfg.px_vert,
        .ss_size = cfg.ss_size,
        .max_iter = cfg.max_iter,
        .out_of_frame_policy = cfg.out_of_frame_policy,
        .fft_filter = if (cfg.fft_filter) 1 else 0,
        .fft_filter_radius = cfg.fft_filter_radius,
        .gpu_chunk_size = cfg.gpu_chunk_size,
        .fft_use_f32 = if (cfg.fft_use_f32) 1 else 0,
        .temporal_seeding = if (cfg.temporal_seeding) 1 else 0,
        .image_filter_kernel = cfg.image_filter_kernel,
        .interp_routine = cfg.interp_routine,
        .corr_crit = cfg.corr_crit,
        .shape_func = cfg.shape_func,
        .optimizer = cfg.optimizer,
        .precision = cfg.precision,
        .threshold = cfg.threshold,
        .fft_filter_threshold = cfg.fft_filter_threshold,
        .fft_filter_corr_power = cfg.fft_filter_corr_power,
        .image_filter_sigma = cfg.image_filter_sigma,
    };
}

pub fn runMultiwindow(
    comptime T: type,
    allocator: std.mem.Allocator,
    img_ref: []const T,
    img_def: []const T,
    cfg: RasterConfig(T),
    levels: []const MwLevelDesc(T),
    finest_u_out: []T,
    finest_v_out: []T,
) HipError!void {
    if (levels.len == 0) {
        return error.HipInvalidArgument;
    }
    const status = switch (T) {
        f32 => blk: {
            const c_levels = try allocator.alloc(hip_c.FelixHipMwLevelF32, levels.len);
            defer allocator.free(c_levels);
            for (levels, 0..) |lvl, ii| {
                c_levels[ii] = toCLevel(f32, hip_c.FelixHipMwLevelF32, lvl);
            }
            const c_cfg = toCConfig(f32, hip_c.FelixHipRasterConfigF32, cfg);
            break :blk hip_c.felix_hip_multiwindow_f32(
                img_ref.ptr,
                img_def.ptr,
                &c_cfg,
                c_levels.ptr,
                c_levels.len,
                finest_u_out.ptr,
                finest_v_out.ptr,
            );
        },
        f64 => blk: {
            const c_levels = try allocator.alloc(hip_c.FelixHipMwLevelF64, levels.len);
            defer allocator.free(c_levels);
            for (levels, 0..) |lvl, ii| {
                c_levels[ii] = toCLevel(f64, hip_c.FelixHipMwLevelF64, lvl);
            }
            const c_cfg = toCConfig(f64, hip_c.FelixHipRasterConfigF64, cfg);
            break :blk hip_c.felix_hip_multiwindow_f64(
                img_ref.ptr,
                img_def.ptr,
                &c_cfg,
                c_levels.ptr,
                c_levels.len,
                finest_u_out.ptr,
                finest_v_out.ptr,
            );
        },
        else => @compileError("Unsupported Felix GPU floating-point type."),
    };
    try checkStatus(status);
}

pub fn runRaster(
    comptime InterpT: type,
    comptime SolverT: type,
    allocator: std.mem.Allocator,
    img_ref: []const InterpT,
    img_def: []const InterpT,
    cfg: RasterConfig(SolverT),
    levels: []const MwLevelDesc(InterpT),
    do_repair: bool,
    finest_neigh_count: ?[]const u8,
    finest_neigh: ?[]const i32,
    results_out: *RasterResults(SolverT),
) HipError!void {
    if (levels.len == 0) {
        return error.HipInvalidArgument;
    }
    const nc_ptr = if (finest_neigh_count) |nc| nc.ptr else null;
    const nb_ptr = if (finest_neigh) |nb| nb.ptr else null;

    const status = if (InterpT == f32 and SolverT == f32) blk: {
        const c_levels = try allocator.alloc(hip_c.FelixHipMwLevelF32, levels.len);
        defer allocator.free(c_levels);
        for (levels, 0..) |lvl, ii| {
            c_levels[ii] = toCLevel(f32, hip_c.FelixHipMwLevelF32, lvl);
        }
        const c_cfg = toCConfig(f32, hip_c.FelixHipRasterConfigF32, cfg);
        var c_res = hip_c.FelixHipResultsF32{
            .u = results_out.u.ptr,
            .v = results_out.v.ptr,
            .cost = results_out.cost.ptr,
            .ftol = results_out.ftol.ptr,
            .xtol = results_out.xtol.ptr,
            .iter = results_out.iter.ptr,
            .converged = results_out.converged.ptr,
            .valid_match = results_out.valid_match.ptr,
            .p = results_out.p.ptr,
            .timings = results_out.timings,
            .workspace = results_out.workspace,
        };
        if (do_repair) {
            break :blk hip_c.felix_hip_raster_repair_f32(
                img_ref.ptr,
                img_def.ptr,
                &c_cfg,
                c_levels.ptr,
                c_levels.len,
                nc_ptr,
                nb_ptr,
                &c_res,
            );
        }
        break :blk hip_c.felix_hip_raster_f32(
            img_ref.ptr,
            img_def.ptr,
            &c_cfg,
            c_levels.ptr,
            c_levels.len,
            &c_res,
        );
    } else if (InterpT == f64 and SolverT == f64) blk: {
        const c_levels = try allocator.alloc(hip_c.FelixHipMwLevelF64, levels.len);
        defer allocator.free(c_levels);
        for (levels, 0..) |lvl, ii| {
            c_levels[ii] = toCLevel(f64, hip_c.FelixHipMwLevelF64, lvl);
        }
        const c_cfg = toCConfig(f64, hip_c.FelixHipRasterConfigF64, cfg);
        var c_res = hip_c.FelixHipResultsF64{
            .u = results_out.u.ptr,
            .v = results_out.v.ptr,
            .cost = results_out.cost.ptr,
            .ftol = results_out.ftol.ptr,
            .xtol = results_out.xtol.ptr,
            .iter = results_out.iter.ptr,
            .converged = results_out.converged.ptr,
            .valid_match = results_out.valid_match.ptr,
            .p = results_out.p.ptr,
            .timings = results_out.timings,
            .workspace = results_out.workspace,
        };
        if (do_repair) {
            break :blk hip_c.felix_hip_raster_repair_f64(
                img_ref.ptr,
                img_def.ptr,
                &c_cfg,
                c_levels.ptr,
                c_levels.len,
                nc_ptr,
                nb_ptr,
                &c_res,
            );
        }
        break :blk hip_c.felix_hip_raster_f64(
            img_ref.ptr,
            img_def.ptr,
            &c_cfg,
            c_levels.ptr,
            c_levels.len,
            &c_res,
        );
    } else if (InterpT == f32 and SolverT == f64) blk: {
        const c_levels = try allocator.alloc(hip_c.FelixHipMwLevelF32, levels.len);
        defer allocator.free(c_levels);
        for (levels, 0..) |lvl, ii| {
            c_levels[ii] = toCLevel(f32, hip_c.FelixHipMwLevelF32, lvl);
        }
        const c_cfg = toCConfig(f64, hip_c.FelixHipRasterConfigF64, cfg);
        var c_res = hip_c.FelixHipResultsF64{
            .u = results_out.u.ptr,
            .v = results_out.v.ptr,
            .cost = results_out.cost.ptr,
            .ftol = results_out.ftol.ptr,
            .xtol = results_out.xtol.ptr,
            .iter = results_out.iter.ptr,
            .converged = results_out.converged.ptr,
            .valid_match = results_out.valid_match.ptr,
            .p = results_out.p.ptr,
            .timings = results_out.timings,
            .workspace = results_out.workspace,
        };
        if (do_repair) {
            break :blk hip_c.felix_hip_raster_repair_mixed(
                img_ref.ptr,
                img_def.ptr,
                &c_cfg,
                c_levels.ptr,
                c_levels.len,
                nc_ptr,
                nb_ptr,
                &c_res,
            );
        }
        break :blk hip_c.felix_hip_raster_mixed(
            img_ref.ptr,
            img_def.ptr,
            &c_cfg,
            c_levels.ptr,
            c_levels.len,
            &c_res,
        );
    } else {
        @compileError("Unsupported Felix GPU (InterpT, SolverT) precision pair.");
    };
    try checkStatus(status);
}
