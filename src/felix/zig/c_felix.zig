// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)

const std = @import("std");
const felix = @import("felix");

const allocator = std.heap.c_allocator;
threadlocal var last_error: [*:0]const u8 = "";

pub const CBuffer = extern struct {
    data: ?*const anyopaque,
    len: usize,
};

pub const CArray = extern struct {
    name: [*:0]const u8,
    buffer: CBuffer,
    kind: u8,
};

const CorrelationRequest = struct {
    config: felix.Config = .{},
    paths: []const []const u8 = &.{},
    right_paths: []const []const u8 = &.{},
    calib_path: ?[]const u8 = null,
    calibration: ?felix.Calib = null,
    frames: usize = 0,
    width: usize = 0,
    height: usize = 0,
    pixel_kind: u8 = 0,
    right_pixel_kind: u8 = 0,
};

const StrainRequest = struct {
    config: felix.StrainConfig = .{},
    filenames: []const []const u8 = &.{},
    nss_x: usize = 0,
    nss_y: usize = 0,
    frames: usize = 0,
    compact: bool = false,
    spatial: bool = false,
};

const Result = union(enum) {
    dic: felix.DicResults,
    strain: felix.StrainResults,

    fn deinit(self: *Result) void {
        switch (self.*) {
            .dic => |*value| felix.deinitDicResults(allocator, value),
            .strain => |*value| felix.deinitStrainResults(allocator, value),
        }
    }
};

fn ownResult(result: Result) !*Result {
    var owned = result;
    errdefer owned.deinit();
    const storage = try allocator.create(Result);
    storage.* = owned;
    return storage;
}

fn bufferSlice(comptime T: type, buffer: CBuffer) ![]const T {
    if (buffer.len == 0) return &.{};
    const ptr = buffer.data orelse return error.MissingBuffer;
    if (@intFromPtr(ptr) % @alignOf(T) != 0) return error.UnalignedBuffer;
    const typed: [*]const T = @ptrCast(@alignCast(ptr));
    return typed[0..buffer.len];
}

fn imagesFromBuffer(
    scratch: std.mem.Allocator,
    request: CorrelationRequest,
    buffer: CBuffer,
    kind: u8,
) ![]const felix.Image {
    if (request.width == 0 or request.height == 0 or request.frames < 2) {
        return error.ImageDimensionMismatch;
    }
    const pixels = try std.math.mul(usize, request.width, request.height);
    const total = try std.math.mul(usize, pixels, request.frames);
    if (buffer.len != total) return error.ImageDimensionMismatch;

    const images = try scratch.alloc(felix.Image, request.frames);
    switch (kind) {
        inline 1, 2, 3, 4, 5 => |value| {
            const T = switch (value) {
                1 => u8,
                2 => u16,
                3 => u32,
                4 => f32,
                5 => f64,
                else => unreachable,
            };
            const samples = try bufferSlice(T, buffer);
            for (images, 0..) |*image, frame| {
                // Felix borrows in-memory images and clones before filtering.
                image.* = .{
                    .width = request.width,
                    .height = request.height,
                    .data = @unionInit(felix.PixelData, @typeName(T), @constCast(
                        samples[frame * pixels ..][0..pixels],
                    )),
                };
            }
        },
        else => return error.InvalidPixelType,
    }
    return images;
}

fn correlate(
    request_json: [*:0]const u8,
    roi_buffer: CBuffer,
    left: CBuffer,
    right: CBuffer,
) !*Result {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const scratch = arena.allocator();
    const request = try std.json.parseFromSliceLeaky(
        CorrelationRequest,
        scratch,
        std.mem.span(request_json),
        .{},
    );

    const roi_bytes = try bufferSlice(u8, roi_buffer);
    const roi = try scratch.alloc(bool, roi_bytes.len);
    for (roi, roi_bytes) |*pixel, byte| pixel.* = byte != 0;

    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const calibration = if (request.calib_path) |path|
        try felix.loadCalibFile(scratch, io, path, ',')
    else
        request.calibration;
    const result = if (request.paths.len != 0) result: {
        if (request.right_paths.len != 0) {
            break :result try felix.correlate3dFiles(
                allocator,
                io,
                request.paths,
                request.right_paths,
                roi,
                calibration orelse return error.MissingCalibration,
                request.config,
            );
        }
        break :result try felix.correlate2dFiles(allocator, io, request.paths, roi, request.config);
    } else result: {
        const images = try imagesFromBuffer(scratch, request, left, request.pixel_kind);
        if (right.len != 0) {
            const right_images = try imagesFromBuffer(scratch, request, right, request.right_pixel_kind);
            break :result try felix.correlate3dImages(
                allocator,
                io,
                images,
                right_images,
                roi,
                calibration orelse return error.MissingCalibration,
                request.config,
            );
        }
        break :result try felix.correlate2dImages(allocator, io, images, roi, request.config);
    };
    return ownResult(.{ .dic = result });
}

fn calculateStrain(
    request_json: [*:0]const u8,
    source: ?*const anyopaque,
    buffers: ?[*]const CBuffer,
) !*Result {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const request = try std.json.parseFromSliceLeaky(
        StrainRequest,
        arena.allocator(),
        std.mem.span(request_json),
        .{},
    );
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const result = if (source) |ptr| result: {
        const handle: *const Result = @ptrCast(@alignCast(ptr));
        const dic = switch (handle.*) {
            .dic => |*value| value,
            .strain => return error.ExpectedDicResults,
        };
        if (dic.stereo) {
            break :result try felix.calculateStrain3dFromDic(
                allocator,
                io,
                dic,
                request.config,
                request.filenames,
            );
        }
        break :result try felix.calculateStrain2dFromDic(
            allocator,
            io,
            dic,
            request.config,
            request.filenames,
        );
    } else result: {
        const data = buffers orelse return error.MissingBuffer;
        const x = try bufferSlice(i32, data[0]);
        const y = try bufferSlice(i32, data[1]);
        const u = try bufferSlice(f64, data[2]);
        const v = try bufferSlice(f64, data[3]);
        const windows = try std.math.mul(usize, request.nss_x, request.nss_y);
        const stride = if (request.compact) x.len else windows;
        const total = try std.math.mul(usize, request.frames, stride);
        const output_size = try std.math.mul(usize, request.frames, windows);
        _ = try std.math.mul(usize, output_size, 6);
        if (windows == 0 or total == 0 or x.len != stride or y.len != stride or
            u.len != total or v.len != total) return error.DimensionMismatch;
        var input: felix.StrainInput = .{
            .nss_x = request.nss_x,
            .nss_y = request.nss_y,
            .num_frames = request.frames,
            .ss_x = x,
            .ss_y = y,
            .u = u,
            .v = v,
            .compact_input = request.compact,
            .use_3d_coordinates = request.spatial,
            .filenames = request.filenames,
        };
        if (request.spatial) {
            for (data[4..8]) |buffer| {
                if (buffer.len != total) return error.DimensionMismatch;
            }
            input.x_mm = try bufferSlice(f64, data[4]);
            input.y_mm = try bufferSlice(f64, data[5]);
            input.z_mm = try bufferSlice(f64, data[6]);
            input.w = try bufferSlice(f64, data[7]);
        }
        break :result try felix.calculateStrain(allocator, io, input, request.config);
    };
    return ownResult(.{ .strain = result });
}

pub export fn felix_last_error() [*:0]const u8 {
    return last_error;
}

pub export fn felix_correlate(
    request: [*:0]const u8,
    roi: CBuffer,
    left: CBuffer,
    right: CBuffer,
) ?*anyopaque {
    return correlate(request, roi, left, right) catch |err| {
        last_error = @errorName(err).ptr;
        return null;
    };
}

pub export fn felix_strain(
    request: [*:0]const u8,
    source: ?*const anyopaque,
    buffers: ?[*]const CBuffer,
) ?*anyopaque {
    return calculateStrain(request, source, buffers) catch |err| {
        last_error = @errorName(err).ptr;
        return null;
    };
}

pub export fn felix_release(result: *anyopaque) void {
    const handle: *Result = @ptrCast(@alignCast(result));
    handle.deinit();
    allocator.destroy(handle);
}

fn arrayView(result: anytype, index: usize, out: *CArray) bool {
    var array_index: usize = 0;
    const info = @typeInfo(@TypeOf(result.*)).@"struct";
    inline for (info.field_names, info.field_types) |name, Field| {
        const T = switch (@typeInfo(Field)) {
            .optional => |opt| opt.child,
            else => Field,
        };
        if (@typeInfo(T) == .pointer and @typeInfo(T).pointer.size == .slice) {
            if (array_index == index) {
                const values: T = if (T == Field)
                    @field(result, name)
                else
                    @field(result, name) orelse @constCast(&.{});
                out.* = .{
                    .name = name.ptr,
                    .buffer = .{ .data = if (values.len == 0) null else values.ptr, .len = values.len },
                    .kind = switch (@typeInfo(T).pointer.child) {
                        u8 => 1,
                        i32 => 2,
                        f64 => 3,
                        else => @compileError("Unsupported Felix result element type"),
                    },
                };
                return true;
            }
            array_index += 1;
        }
    }
    return false;
}

pub export fn felix_result_array(result: *const anyopaque, index: usize, out: *CArray) bool {
    const handle: *const Result = @ptrCast(@alignCast(result));
    return switch (handle.*) {
        .dic => |*value| arrayView(value, index, out),
        .strain => |*value| arrayView(value, index, out),
    };
}

pub export fn felix_result_shape(
    result: *const anyopaque,
    frames: *usize,
    points: *usize,
    grid_x: *usize,
    grid_y: *usize,
) void {
    const handle: *const Result = @ptrCast(@alignCast(result));
    switch (handle.*) {
        .dic => |*dic| {
            frames.* = dic.num_frames;
            points.* = dic.num_ss;
            grid_x.* = dic.num_ss_x;
            grid_y.* = dic.num_ss_y;
        },
        .strain => |*strain| {
            frames.* = strain.num_frames;
            points.* = strain.nwindows;
            grid_x.* = strain.nss_x;
            grid_y.* = strain.nss_y;
        },
    }
}
