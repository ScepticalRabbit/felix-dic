// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const parachunkexec = @import("parachunkexec.zig");
const TiffHandle = opaque {};

const TIFFTAG_IMAGEWIDTH: u32 = 256;
const TIFFTAG_IMAGELENGTH: u32 = 257;
const TIFFTAG_BITSPERSAMPLE: u32 = 258;
const TIFFTAG_SAMPLESPERPIXEL: u32 = 277;
const TIFFTAG_SAMPLEFORMAT: u32 = 339;
const SAMPLEFORMAT_UINT: u16 = 1;
const SAMPLEFORMAT_IEEEFP: u16 = 3;

extern "c" fn TIFFSetWarningHandler(handler: ?*const anyopaque) ?*const anyopaque;
extern "c" fn TIFFOpen(filename: [*:0]const u8, mode: [*:0]const u8) ?*TiffHandle;
extern "c" fn TIFFClose(tif: *TiffHandle) void;
extern "c" fn TIFFGetField(tif: *TiffHandle, tag: u32, ...) c_int;
extern "c" fn TIFFGetFieldDefaulted(tif: *TiffHandle, tag: u32, ...) c_int;
extern "c" fn TIFFScanlineSize(tif: *TiffHandle) isize;
extern "c" fn TIFFReadScanline(
    tif: *TiffHandle,
    buf: *anyopaque,
    row: u32,
    sample: u16,
) c_int;

pub const PixelData = union(enum) {
    u8: []u8,
    u16: []u16,
    u32: []u32,
    f32: []f32,
    f64: []f64,
};

pub const Image = struct {
    width: usize,
    height: usize,
    data: PixelData,

    pub fn deinit(self: *Image, allocator: std.mem.Allocator) void {
        switch (self.data) {
            .u8 => |slice| allocator.free(slice),
            .u16 => |slice| allocator.free(slice),
            .u32 => |slice| allocator.free(slice),
            .f32 => |slice| allocator.free(slice),
            .f64 => |slice| allocator.free(slice),
        }
        self.width = 0;
        self.height = 0;
    }

    pub fn clone(self: Image, allocator: std.mem.Allocator) !Image {
        const cloned_data: PixelData = switch (self.data) {
            .u8 => |slice| .{ .u8 = try allocator.dupe(u8, slice) },
            .u16 => |slice| .{ .u16 = try allocator.dupe(u16, slice) },
            .u32 => |slice| .{ .u32 = try allocator.dupe(u32, slice) },
            .f32 => |slice| .{ .f32 = try allocator.dupe(f32, slice) },
            .f64 => |slice| .{ .f64 = try allocator.dupe(f64, slice) },
        };
        return Image{
            .width = self.width,
            .height = self.height,
            .data = cloned_data,
        };
    }

    pub fn getPixelF64(self: Image, px_x: usize, px_y: usize) f64 {
        const idx = px_y * self.width + px_x;
        return switch (self.data) {
            .u8 => |slice| @floatFromInt(slice[idx]),
            .u16 => |slice| @floatFromInt(slice[idx]),
            .u32 => |slice| @floatFromInt(slice[idx]),
            .f32 => |slice| @floatCast(slice[idx]),
            .f64 => |slice| slice[idx],
        };
    }
};

pub const ImageError = error{
    OpenFailed,
    ReadFailed,
    UnsupportedFormat,
    InvalidFilterKernel,
    InvalidFilterSigma,
    OutOfMemory,
};

pub fn readTiff(
    allocator: std.mem.Allocator,
    path: []const u8,
) ImageError!Image {
    const path_z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(path_z);
    @memcpy(path_z, path);

    // Silence verbose libtiff warnings for non-standard tags
    _ = TIFFSetWarningHandler(null);

    const tif = TIFFOpen(path_z.ptr, "r") orelse return error.OpenFailed;
    defer TIFFClose(tif);

    var width_u32: u32 = 0;
    var height_u32: u32 = 0;
    var bps: u16 = 8;
    var spp: u16 = 1;
    var sample_format: u16 = SAMPLEFORMAT_UINT;

    _ = TIFFGetField(tif, TIFFTAG_IMAGEWIDTH, &width_u32);
    _ = TIFFGetField(tif, TIFFTAG_IMAGELENGTH, &height_u32);
    _ = TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bps);
    _ = TIFFGetField(tif, TIFFTAG_SAMPLESPERPIXEL, &spp);
    _ = TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &sample_format);

    const width: usize = @intCast(width_u32);
    const height: usize = @intCast(height_u32);
    const spp_usize: usize = @intCast(spp);
    const scanline_bytes_raw = TIFFScanlineSize(tif);
    if (scanline_bytes_raw <= 0 or width == 0 or height == 0) {
        return error.ReadFailed;
    }
    const scanline_bytes: usize = @intCast(scanline_bytes_raw);
    const scanline = try allocator.alignedAlloc(u8, .@"8", scanline_bytes);
    defer allocator.free(scanline);

    const num_pixels = width * height;

    if (sample_format == SAMPLEFORMAT_UINT and bps == 8) {
        const buf = try allocator.alloc(u8, num_pixels);
        errdefer allocator.free(buf);
        for (0..height) |rr| {
            if (TIFFReadScanline(tif, scanline.ptr, @intCast(rr), 0) < 0) {
                return error.ReadFailed;
            }
            const dst_row = buf[rr * width .. (rr + 1) * width];
            if (spp_usize == 1) {
                @memcpy(dst_row, scanline[0..width]);
            } else {
                for (0..width) |cc| {
                    dst_row[cc] = scanline[cc * spp_usize];
                }
            }
        }
        return Image{ .width = width, .height = height, .data = .{ .u8 = buf } };
    }

    if (sample_format == SAMPLEFORMAT_UINT and bps == 16) {
        const buf = try allocator.alloc(u16, num_pixels);
        errdefer allocator.free(buf);
        const scan_u16: [*]const u16 = @ptrCast(@alignCast(scanline.ptr));
        for (0..height) |rr| {
            if (TIFFReadScanline(tif, scanline.ptr, @intCast(rr), 0) < 0) {
                return error.ReadFailed;
            }
            const dst_row = buf[rr * width .. (rr + 1) * width];
            if (spp_usize == 1) {
                @memcpy(dst_row, scan_u16[0..width]);
            } else {
                for (0..width) |cc| {
                    dst_row[cc] = scan_u16[cc * spp_usize];
                }
            }
        }
        return Image{ .width = width, .height = height, .data = .{ .u16 = buf } };
    }

    if (sample_format == SAMPLEFORMAT_UINT and bps == 32) {
        const buf = try allocator.alloc(u32, num_pixels);
        errdefer allocator.free(buf);
        const scan_u32: [*]const u32 = @ptrCast(@alignCast(scanline.ptr));
        for (0..height) |rr| {
            if (TIFFReadScanline(tif, scanline.ptr, @intCast(rr), 0) < 0) {
                return error.ReadFailed;
            }
            const dst_row = buf[rr * width .. (rr + 1) * width];
            if (spp_usize == 1) {
                @memcpy(dst_row, scan_u32[0..width]);
            } else {
                for (0..width) |cc| {
                    dst_row[cc] = scan_u32[cc * spp_usize];
                }
            }
        }
        return Image{ .width = width, .height = height, .data = .{ .u32 = buf } };
    }

    if (sample_format == SAMPLEFORMAT_IEEEFP and bps == 32) {
        const buf = try allocator.alloc(f32, num_pixels);
        errdefer allocator.free(buf);
        const scan_f32: [*]const f32 = @ptrCast(@alignCast(scanline.ptr));
        for (0..height) |rr| {
            if (TIFFReadScanline(tif, scanline.ptr, @intCast(rr), 0) < 0) {
                return error.ReadFailed;
            }
            const dst_row = buf[rr * width .. (rr + 1) * width];
            if (spp_usize == 1) {
                @memcpy(dst_row, scan_f32[0..width]);
            } else {
                for (0..width) |cc| {
                    dst_row[cc] = scan_f32[cc * spp_usize];
                }
            }
        }
        return Image{ .width = width, .height = height, .data = .{ .f32 = buf } };
    }

    return error.UnsupportedFormat;
}

fn filterFloatSlice(
    comptime T: type,
    allocator: std.mem.Allocator,
    exec: ?*parachunkexec.ParaChunkExecutor,
    data: []T,
    width: usize,
    height: usize,
    kernel_size: usize,
    sigma: f64,
) ImageError!void {
    const radius: isize = @intCast(kernel_size / 2);
    const denom: T = @floatCast(2.0 * sigma * sigma);
    const kernel = try allocator.alloc(T, kernel_size);
    defer allocator.free(kernel);

    var sum: T = 0;
    var kk: isize = -radius;
    while (kk <= radius) : (kk += 1) {
        const k_sq: T = @floatFromInt(kk * kk);
        const weight: T = @exp(-k_sq / denom);
        kernel[@intCast(kk + radius)] = weight;
        sum += weight;
    }
    for (kernel) |*weight| {
        weight.* /= sum;
    }

    const workers: usize = if (exec) |ex| ex.workers_num else 1;
    const line_len = @max(width, height);
    const scratch = try allocator.alloc(T, workers * line_len);
    defer allocator.free(scratch);

    const Ctx = struct {
        data: []T,
        kernel: []const T,
        scratch: []T,
        line_len: usize,
        width: usize,
        height: usize,
        radius: isize,

        fn horizRange(
            ctx_ptr: *anyopaque,
            worker_idx: usize,
            start_y: usize,
            end_y: usize,
        ) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const off = worker_idx * self.line_len;
            const line = self.scratch[off .. off + self.line_len];
            const max_x: isize = @intCast(self.width - 1);
            for (start_y..end_y) |yy| {
                const row_offset = yy * self.width;
                @memcpy(line[0..self.width], self.data[row_offset .. row_offset + self.width]);
                for (0..self.width) |xx| {
                    var accum: T = 0;
                    const xx_i: isize = @intCast(xx);
                    var tap: isize = -self.radius;
                    while (tap <= self.radius) : (tap += 1) {
                        const cx: usize = @intCast(std.math.clamp(xx_i + tap, 0, max_x));
                        accum += line[cx] * self.kernel[@intCast(tap + self.radius)];
                    }
                    self.data[row_offset + xx] = accum;
                }
            }
        }

        fn vertRange(
            ctx_ptr: *anyopaque,
            worker_idx: usize,
            start_x: usize,
            end_x: usize,
        ) void {
            const self: *@This() = @ptrCast(@alignCast(ctx_ptr));
            const off = worker_idx * self.line_len;
            const line = self.scratch[off .. off + self.line_len];
            const max_y: isize = @intCast(self.height - 1);
            for (start_x..end_x) |xx| {
                for (0..self.height) |yy| {
                    line[yy] = self.data[yy * self.width + xx];
                }
                for (0..self.height) |yy| {
                    var accum: T = 0;
                    const yy_i: isize = @intCast(yy);
                    var tap: isize = -self.radius;
                    while (tap <= self.radius) : (tap += 1) {
                        const cy: usize = @intCast(std.math.clamp(yy_i + tap, 0, max_y));
                        accum += line[cy] * self.kernel[@intCast(tap + self.radius)];
                    }
                    self.data[yy * self.width + xx] = accum;
                }
            }
        }
    };

    var ctx = Ctx{
        .data = data,
        .kernel = kernel,
        .scratch = scratch,
        .line_len = line_len,
        .width = width,
        .height = height,
        .radius = radius,
    };

    if (exec) |ex| {
        ex.runStaticRange(&ctx, Ctx.horizRange, height) catch unreachable;
        ex.runStaticRange(&ctx, Ctx.vertRange, width) catch unreachable;
    } else {
        Ctx.horizRange(&ctx, 0, 0, height);
        Ctx.vertRange(&ctx, 0, 0, width);
    }
}

pub fn applyGaussianFilter(
    allocator: std.mem.Allocator,
    exec: ?*parachunkexec.ParaChunkExecutor,
    kernel_size: i32,
    sigma: f64,
    img: *Image,
) ImageError!void {
    if (kernel_size < 0 or @mod(kernel_size, 2) == 0) {
        return error.InvalidFilterKernel;
    }
    if (kernel_size <= 1) {
        return;
    }
    if (sigma <= 0.0) {
        return error.InvalidFilterSigma;
    }
    if (img.width == 0 or img.height == 0) {
        return;
    }

    const ksize: usize = @intCast(kernel_size);
    const num_pixels = img.width * img.height;

    switch (img.data) {
        .u8 => |slice| {
            const buf = try allocator.alloc(f32, num_pixels);
            for (slice, 0..) |val, ii| {
                buf[ii] = @floatFromInt(val);
            }
            allocator.free(slice);
            img.data = .{ .f32 = buf };
            try filterFloatSlice(
                f32,
                allocator,
                exec,
                buf,
                img.width,
                img.height,
                ksize,
                sigma,
            );
        },
        .u16 => |slice| {
            const buf = try allocator.alloc(f32, num_pixels);
            for (slice, 0..) |val, ii| {
                buf[ii] = @floatFromInt(val);
            }
            allocator.free(slice);
            img.data = .{ .f32 = buf };
            try filterFloatSlice(
                f32,
                allocator,
                exec,
                buf,
                img.width,
                img.height,
                ksize,
                sigma,
            );
        },
        .u32 => |slice| {
            const buf = try allocator.alloc(f32, num_pixels);
            for (slice, 0..) |val, ii| {
                buf[ii] = @floatFromInt(val);
            }
            allocator.free(slice);
            img.data = .{ .f32 = buf };
            try filterFloatSlice(
                f32,
                allocator,
                exec,
                buf,
                img.width,
                img.height,
                ksize,
                sigma,
            );
        },
        .f32 => |slice| {
            try filterFloatSlice(
                f32,
                allocator,
                exec,
                slice,
                img.width,
                img.height,
                ksize,
                sigma,
            );
        },
        .f64 => |slice| {
            try filterFloatSlice(
                f64,
                allocator,
                exec,
                slice,
                img.width,
                img.height,
                ksize,
                sigma,
            );
        },
    }
}
