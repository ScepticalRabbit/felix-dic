// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");

pub const RoiMask = struct {
    width: usize,
    height: usize,
    mask: []bool,

    pub fn deinit(self: *RoiMask, allocator: std.mem.Allocator) void {
        allocator.free(self.mask);
        self.width = 0;
        self.height = 0;
    }

    pub fn initRectBoundary(
        allocator: std.mem.Allocator,
        width: usize,
        height: usize,
        left: usize,
        right: usize,
        top: usize,
        bottom: usize,
    ) !RoiMask {
        const mask = try allocator.alloc(bool, width * height);
        @memset(mask, false);

        // Matches pyvale RegionOfInterest.rect_boundary:
        // mask[bottom : height - top, left : width - right] = true
        const x_end = if (right < width) width - right else 0;
        const y_end = if (top < height) height - top else 0;

        if (left < x_end and bottom < y_end) {
            for (bottom..y_end) |yy| {
                const row_offset = yy * width;
                for (left..x_end) |xx| {
                    mask[row_offset + xx] = true;
                }
            }
        }

        return RoiMask{
            .width = width,
            .height = height,
            .mask = mask,
        };
    }

    /// Loads a raw binary ROI mask file containing `width * height` bytes
    /// where non-zero means inside the ROI.
    pub fn loadRawBytes(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        width: usize,
        height: usize,
    ) !RoiMask {
        const expected = width * height;
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);

        const raw = try allocator.alloc(u8, expected);
        defer allocator.free(raw);

        var total_read: usize = 0;
        while (total_read < expected) {
            const read_n = try file.readPositionalAll(io, raw[total_read..], total_read);
            if (read_n == 0) {
                return error.UnexpectedEndOfFile;
            }
            total_read += read_n;
        }

        const mask = try allocator.alloc(bool, expected);
        for (raw, 0..) |byte_val, ii| {
            mask[ii] = byte_val != 0;
        }

        return RoiMask{
            .width = width,
            .height = height,
            .mask = mask,
        };
    }
};
