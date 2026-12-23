// --------------------------------------------------------------------------------------
// Felix: A Native Zig Digital Image Correlation (DIC) Engine
// Adapted from Riley/Feebee scalingpolicy.zig (MIT License)
//
// Copyright (c) 2025-2026 The Computer Aided Validation Team
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis (Riley)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

const std = @import("std");
const parachunkexec = @import("parachunkexec.zig");

/// Owns a `std.Io.Threaded` worker pool sized to `workers - 1` helper threads so the
/// calling thread participates as the final worker with zero oversubscription.
/// Do not move or copy while an executor derived from it is in use.
pub const ManagedThreadPool = struct {
    threaded: std.Io.Threaded,
    workers: u16,

    pub fn init(
        outer_alloc: std.mem.Allocator,
        thread_budget: u16,
    ) ManagedThreadPool {
        const clamped_workers = @max(@as(u16, 1), thread_budget);
        const limit: std.Io.Limit = if (clamped_workers == 1)
            .nothing
        else
            .limited(clamped_workers - 1);
        return .{
            .threaded = std.Io.Threaded.init(outer_alloc, .{
                .argv0 = .empty,
                .environ = .empty,
                .async_limit = limit,
                .concurrent_limit = limit,
            }),
            .workers = clamped_workers,
        };
    }

    pub fn deinit(self: *ManagedThreadPool) void {
        self.threaded.deinit();
        self.* = undefined;
    }

    pub fn io(self: *ManagedThreadPool) std.Io {
        return self.threaded.io();
    }

    pub fn executor(self: *ManagedThreadPool) parachunkexec.ParaChunkExecutor {
        return parachunkexec.ParaChunkExecutor.init(
            self.threaded.io(),
            self.workers,
        );
    }
};

pub fn resolveWorkerBudget(requested: usize) u16 {
    if (requested > 0) {
        const clamped = @min(requested, std.math.maxInt(u16));
        return @max(@as(u16, 1), @as(u16, @intCast(clamped)));
    }
    const cpu_count = std.Thread.getCpuCount() catch 1;
    const clamped = @min(cpu_count, std.math.maxInt(u16));
    return @max(@as(u16, 1), @as(u16, @intCast(clamped)));
}
